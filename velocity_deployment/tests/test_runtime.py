"""本地假传输复用实际订阅回调、共享内存、控制检查和电机报文编码。"""

import io
import json
import multiprocessing
import struct
import sys
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from contextlib import ExitStack
from threading import Thread
from time import monotonic_ns, sleep
from types import SimpleNamespace as Box
from unittest.mock import Mock, patch

import numpy as np

from velocity_deployment import live, robot_runtime as rt
from velocity_deployment.observe_robot import HERE, Reading, command_values
from velocity_deployment.process_observer import ProcessObserver
from velocity_deployment.remote_control import (
    decode_buttons,
    decode_stick,
    RemoteStart,
    START_BUTTONS,
    STOP_BUTTON,
    RemoteStopped,
    VelocityCommand,
)
from velocity_deployment.robot_standing import VelocityPackage, predicted_torque, limit_estimated_torque
from velocity_deployment.velocity import (
    VelocityModel,
    VelocityControl,
    MODEL_BUTTONS,
    WALK_BUTTONS,
    ZERO_BUTTONS,
)


def payload(buttons=0, axes=(0.0, 0.0, 0.0, 0.0)):
    lx, ly, rx, ry = axes
    return struct.pack("<2xH5f16x", buttons, lx, rx, ry, 0.75, ly)


def feedback(package, *, handle=12, tick=1, buttons=0, axes=(0, 0, 0, 0)):
    motors = [Box(q=q, dq=0.0, tau_est=0.0, mode=1) for q in package.offset]
    return Box(
        tick=tick,
        mode_machine=5,
        mode_pr=0,
        motor_state=motors + [Box(mode=0)] * 6,
        sample_info=Box(publication_handle=handle),
        wireless_remote=payload(buttons, axes),
        imu_state=Box(quaternion=[1.0, 0, 0, 0], gyroscope=[0.0, 0, 0]),
    )


def lowcmd():
    return Box(
        mode_machine=5,
        mode_pr=0,
        motor_cmd=[Box(q=0.0, dq=0.0, kp=0.0, kd=0.0, tau=0.0, mode=0) for _ in range(35)],
    )


def mock_receive_feedback(button_value, *args, **kwargs):
    """spawn 子进程用内存订阅端产生回调，随后走部署代码的完整接收循环。"""
    from velocity_deployment.process_observer import receive_feedback

    package = VelocityPackage()

    class Subscriber:
        def __init__(self, name, kind):
            assert name == "rt/lowstate"

        def Init(self, callback):
            def publish():
                tick = 0
                while True:
                    tick += 1
                    callback(
                        feedback(package, tick=tick, buttons=button_value.value, axes=(0.25, -0.5, 0.5, 0.75))
                    )
                    sleep(0.001)

            Thread(target=publish, daemon=True).start()

    modules = {
        "unitree_sdk2py.core.channel": Box(
            ChannelFactoryInitialize=lambda *_: None, ChannelSubscriber=Subscriber
        ),
        "unitree_sdk2py.idl.unitree_hg.msg.dds_": Box(LowCmd_=object, LowState_=object),
    }
    with patch.dict(sys.modules, modules):
        receive_feedback("mock", *args, **kwargs)


class Checks(unittest.TestCase):
    def setUp(self):
        self.p = VelocityPackage()
        self.msg = feedback(self.p)
        self.state, self.base, self.gyro = self.read()
        self.hold = live.hold_frame(self.p, self.state, np.column_stack((self.p.kp, self.p.kd)))

    def read(self, age=0):
        return self.p.validate_state(Reading(monotonic_ns() - age, 12, self.msg))

    def test_remote_only_entry(self):
        with ExitStack() as stack:
            stack.enter_context(patch.object(sys, "argv", ["live", "--check-remote"]))
            subscribe = stack.enter_context(patch.object(live, "Observer"))
            observer = subscribe.return_value
            observer.remote.side_effect = [
                (0, None, 0, None),
                (monotonic_ns(), 0, 0, (0.0, 0.0, 0.0, 0.0)),
                KeyboardInterrupt(),
            ]
            stack.enter_context(patch.object(live, "sleep"))
            output = stack.enter_context(patch("builtins.print"))
            for obj in (
                "VelocityPackage",
                "VelocityModel",
                "ProcessObserver",
                "ModeQuery",
                "schedule",
                "execute",
            ):
                stack.enter_context(patch.object(live, obj, side_effect=AssertionError(obj)))
            live.main()
            subscribe.assert_called_once_with("enP2p1s0", receive_command=False)
            output.assert_called_once()
            observer.state_channel.Close.assert_called_once()

    def test_remote_only_rejects_stale_feedback(self):
        with patch.object(live, "Observer") as subscribe:
            observer = subscribe.return_value
            observer.remote.return_value = (1, 0, 0, (0.0,) * 4)
            with self.assertRaisesRegex(RuntimeError, "过期"):
                live.check_remote("mock", False)
            observer.state_channel.Close.assert_called_once()

    def test_remote(self):
        raw = payload(STOP_BUTTON, (0.25, -0.5, 1, -0.75))
        self.assertEqual(decode_stick(raw), (0.25, -0.5, 1, -0.75))
        self.assertEqual(decode_buttons(raw), STOP_BUTTON)
        self.assertIsNone(decode_stick(raw[:-1]))
        self.assertIsNone(decode_buttons(raw[:-1]))
        c = VelocityCommand(self.p.config)
        np.testing.assert_allclose(c.mapped((0.08, -0.08, 0.07, 1)), 0)
        np.testing.assert_allclose(c.mapped((1, -1, 1, 0.5)), [-0.3, -0.35, -0.5])
        c.update((-1, 1, -1, 0), True, 0.02)
        self.assertAlmostEqual(np.linalg.norm(c.current[:2]), 0.02)
        self.assertAlmostEqual(c.current[2], 0.03)
        np.testing.assert_equal(c.update((1, 1, 1, 1), False, 0.02), [0, 0, 0])
        c = VelocityCommand(dict(self.p.config, polarity=[-1, 1, 1]), True)
        np.testing.assert_equal(c.mapped((-1, -1, 1, 0)), [0.8, 0.0, 0.5])
        for stick in (None, [0] * 3, [2] * 4, [np.nan] * 4):
            with self.assertRaises(ValueError):
                c.mapped(stick)

    def test_phase_and_history(self):
        model = Mock(package=self.p)
        model.action.return_value = np.ones(29) * 0.2
        c = VelocityControl(model, self.hold)

        def step(key=0, now=0, stick=(0, 1, 0, 0)):
            frame = c.step(self.state, self.base, self.gyro, stick, key, now)
            c.submitted(frame)
            return frame

        step(MODEL_BUTTONS)
        self.assertEqual(c.phase, "HOLD")
        step()
        step(WALK_BUTTONS)
        self.assertEqual(c.phase, "HOLD")
        step()
        prior = self.hold
        for i in range(70):
            frame = step(MODEL_BUTTONS if not i else 0)
            self.assertLessEqual(abs(frame[:, 0] - prior[:, 0]).max(), 0.040001)
            np.testing.assert_equal(model.record_position_target.call_args.args[0], frame[:, 0])
            prior = frame
        self.assertEqual(c.phase, "ZERO_READY")
        step(ZERO_BUTTONS)
        step()
        step(WALK_BUTTONS, 2_999_999_999)
        self.assertEqual(c.phase, "ZERO_VEL_STAND")
        self.gyro[0] = 1.0
        step(now=3_000_000_000)
        self.gyro[0] = 0.0
        step(now=4_000_000_000)
        step(WALK_BUTTONS, 7_000_000_000)
        self.assertEqual(c.phase, "WALK")
        step()
        step(ZERO_BUTTONS)
        self.assertEqual(c.phase, "ZERO_VEL_STAND")
        np.testing.assert_equal(c.command.current, [0, 0, 0])
        for key in (STOP_BUTTON, STOP_BUTTON | 32, None):
            with self.assertRaises(RemoteStopped):
                step(key)

    def test_takeover_combo(self):
        t = RemoteStart()
        self.assertFalse(t.update(1, START_BUTTONS))
        self.assertFalse(t.update(2, 0))
        self.assertFalse(t.update(3, START_BUTTONS))
        self.assertTrue(t.update(500_000_003, START_BUTTONS))

    def test_state_limits(self):
        for field, value in (("mode", 0), ("q", 9.0), ("dq", -11.1), ("tau_est", 71.0), ("tau_est", np.nan)):
            with self.subTest(field=field), patch.object(self.msg.motor_state[0], field, value):
                with self.assertRaises(RuntimeError):
                    self.read()
        for field, value in (
            ("gyroscope", [0, 3.51, 0]),
            ("quaternion", [0, 1, 0, 0]),
            ("quaternion", [0] * 4),
        ):
            with self.subTest(field=field), patch.object(self.msg.imu_state, field, value):
                with self.assertRaises(RuntimeError):
                    self.read()
        with self.assertRaises(RuntimeError):
            self.read(41_000_000)

    def test_target_limits(self):
        frame = self.hold.copy()
        frame[:, 4] = self.p.torque_limits[:, 1]
        with self.assertRaises(RuntimeError):
            self.p.validate_frame(frame, self.state)
        limit_estimated_torque(frame, self.state, self.p.torque_limits, 0.8)
        np.testing.assert_allclose(predicted_torque(frame, self.state), self.p.torque_limits[:, 1] * 0.8)
        frame[0, 0] += 2.01
        with self.assertRaises(RuntimeError):
            self.p.validate_frame(frame, self.state)
        frame = self.hold.copy()
        self.state[4, 0] = self.p.soft_limits[4, 0] + 0.01
        self.state[4, 1] = -1.0
        frame[4, 0] = -1.8
        self.p.protect_position(frame, self.state)
        self.assertEqual(frame[4, 0], self.p.soft_limits[4, 0])

    def test_watchdogs(self):
        log = Mock()
        for clock, target, sent in ((41_000_000, 0, 40_000_000), (41_000_000, 40_000_000, 0)):
            with self.assertRaises(RuntimeError):
                rt.validate_send_timing(log, clock, clock, target, sent)
        rt.validate_send_timing(log, 40_000_000, 0, 0, 0)
        with self.assertRaises(RuntimeError):
            live.check_compute(0, 20_000_000)
        with self.assertRaises(RuntimeError):
            rt.check_command_sources({4: 10, 5: 11}, 10, 4)
        with self.assertRaises(RuntimeError):
            rt.check_feedback_source(Reading(5, 8, None), 4)
        with self.assertRaises(RuntimeError):
            ProcessObserver("mock").snapshot()
        log = rt.DriveLog(HERE, io.StringIO(), io.StringIO())
        with patch.object(log.frames, "write", side_effect=OSError("模拟写入失败")):
            with self.assertRaisesRegex(RuntimeError, "写入失败"), log:
                log.frame(time_ns=0)

    def test_log_queue_full(self):
        log = rt.DriveLog(HERE, io.StringIO(), io.StringIO())
        for _ in range(log.pending.maxsize + 1):
            log.frame(time_ns=0)
        with self.assertRaisesRegex(RuntimeError, "队列已满"):
            log.check()

    def test_missing_enable_and_stale_target(self):
        writer, observer = Mock(handle=77), Mock()
        observer.remote.return_value = monotonic_ns(), 0, 0, (0.0,) * 4
        for motor in self.msg.motor_state:
            motor.mode = 0
        observer.latest.side_effect = lambda: (Reading(monotonic_ns(), 12, self.msg), None, {})
        seed = observer.latest()[0]
        with self.assertRaisesRegex(RuntimeError, "40 毫秒"):
            live.confirm_enabled(observer, writer, self.p, self.hold, 0, seed)
        writer.send.reset_mock()
        with self.assertRaisesRegex(RuntimeError, "过期"):
            live.guarded_send(observer, writer, self.p, self.hold, 0, 12, enabled=False, valid_until=0)
        writer.send.assert_not_called()

    def test_confirm_enabled_crosses_official_teardown_window(self):
        official_last_ns = 10_000_000_000
        now = official_last_ns + 370_000_000
        tick = 100
        writer, observer, log = Mock(handle=77), Mock(), Mock()

        def latest():
            nonlocal tick
            tick += 1
            msg = feedback(self.p, tick=tick)
            elapsed_ms = (now - official_last_ns) / 1e6
            if 386.0 <= elapsed_ms <= 396.0:
                for motor in msg.motor_state[:29]:
                    motor.mode = 0
            return Reading(now, 12, msg), None, {77: now}

        def advance(deadline):
            nonlocal now
            now = max(now, deadline)

        observer.latest.side_effect = latest
        observer.remote.side_effect = lambda: (now, 0, 0, (0.0,) * 4)
        seed = Reading(now - 2_000_000, 12, feedback(self.p, tick=99))
        with ExitStack() as stack:
            for module in ("live", "robot_runtime", "robot_standing"):
                stack.enter_context(
                    patch("velocity_deployment." + module + ".monotonic_ns", side_effect=lambda: now)
                )
            stack.enter_context(patch.object(rt, "wait_until", side_effect=advance))
            confirmed_ns = live.confirm_enabled(
                observer,
                writer,
                self.p,
                self.hold,
                official_last_ns + 40_000_000,
                seed,
                official_last_ns=official_last_ns,
                log=log,
            )
        self.assertGreaterEqual(confirmed_ns, official_last_ns + live.ENABLE_CLEAR_AFTER_OFFICIAL_NS + 4_000_000)
        self.assertGreaterEqual(writer.send.call_count, 30)
        events = {call.kwargs["event"]: call.kwargs for call in log.event.call_args_list}
        self.assertIn("first_motor_frame", events)
        self.assertLessEqual(events["first_motor_frame"]["kp_max"], 100.0)
        self.assertIn("enabled", events)
        self.assertTrue(events["enabled"]["saw_mode_zero_dip"])

    def test_confirm_enabled_fails_if_mode_zero_persists_after_teardown(self):
        official_last_ns = 10_000_000_000
        now = official_last_ns + 370_000_000
        tick = 100
        writer, observer = Mock(handle=77), Mock()

        def latest():
            nonlocal tick
            tick += 1
            msg = feedback(self.p, tick=tick)
            if (now - official_last_ns) / 1e6 >= 386.0:
                for motor in msg.motor_state[:29]:
                    motor.mode = 0
            return Reading(now, 12, msg), None, {77: now}

        def advance(deadline):
            nonlocal now
            now = max(now, deadline)

        observer.latest.side_effect = latest
        observer.remote.side_effect = lambda: (now, 0, 0, (0.0,) * 4)
        seed = Reading(now - 2_000_000, 12, feedback(self.p, tick=99))
        with ExitStack() as stack:
            for module in ("live", "robot_runtime", "robot_standing"):
                stack.enter_context(
                    patch("velocity_deployment." + module + ".monotonic_ns", side_effect=lambda: now)
                )
            stack.enter_context(patch.object(rt, "wait_until", side_effect=advance))
            with self.assertRaisesRegex(RuntimeError, "掉使能轴数 29/29"):
                live.confirm_enabled(
                    observer,
                    writer,
                    self.p,
                    self.hold,
                    official_last_ns + 40_000_000,
                    seed,
                    official_last_ns=official_last_ns,
                )

    def test_wait_writer_matched(self):
        self.assertIsNone(rt.wait_writer_matched(Box(matched_count=lambda: None), minimum=2, timeout_s=0.05))
        counts = iter([1, 1, 2])
        self.assertEqual(
            rt.wait_writer_matched(Box(matched_count=lambda: next(counts)), minimum=2, timeout_s=0.2), 2
        )
        with self.assertRaisesRegex(RuntimeError, "未匹配到远端订阅"):
            rt.wait_writer_matched(Box(matched_count=lambda: 1), minimum=2, timeout_s=0.01)

    def test_phase_prompts(self):
        self.assertIn("R1 + A", live.phase_prompt("HOLD"))
        self.assertIn("请勿放绳", live.phase_prompt("HANDOVER"))
        self.assertIn("R1 + Y", live.phase_prompt("ZERO_READY"))
        self.assertIn("完全松完", live.phase_prompt("ZERO_VEL_STAND", "ZERO_READY"))
        self.assertIn("回到阶段", live.phase_prompt("ZERO_VEL_STAND", "WALK"))
        self.assertIn("R1 + Y", live.phase_prompt("WALK"))
        self.assertIn("R1 + X", live.WALK_READY_PROMPT)

    def test_model_interface(self):
        options = Mock()
        options.get_inputs.return_value = [Box(name="obs", shape=[1, 933], type="tensor(float)")]
        options.get_outputs.return_value = [Box(name="actions", shape=[1, 29], type="tensor(float)")]
        options.get_modelmeta.return_value.custom_metadata_map = {"joint_names": "wrong"}
        with patch("velocity_deployment.velocity.ort.InferenceSession", return_value=options):
            with self.assertRaisesRegex(ValueError, "joint_names"):
                VelocityModel(self.p, "mock")
            options.get_modelmeta.return_value.custom_metadata_map = {}
            for attr, value in (("type", "tensor(double)"), ("name", "state"), ("shape", [1, 930])):
                with patch.object(options.get_inputs()[0], attr, value), self.assertRaises(ValueError):
                    VelocityModel(self.p, "mock")
            options.get_outputs.return_value = []
            with self.assertRaises(ValueError):
                VelocityModel(self.p, "mock")

    def test_shadow_and_release(self):
        # 用受控单调时钟驱动 600 次预检，也可检查退出前后的静默窗口。
        now = 5_000_000_000
        released = False
        last_official = now
        obs, query, log = Mock(), Mock(), Mock()
        command = lowcmd()
        with np.load(HERE / "assets/standing.npz") as data:
            values = np.vstack((data["captured_command"], data["captured_extension"]))
        for motor, row in zip(command.motor_cmd, values):
            motor.q, motor.dq, motor.kp, motor.kd, motor.tau, motor.mode = row
        # 官方实测命令与实测站姿配对。
        with np.load(HERE / "assets/standing.npz") as data:
            for motor, q in zip(self.msg.motor_state, data["captured_q"]):
                motor.q = q

        def latest():
            nonlocal last_official
            if not released:
                last_official = now
            return Reading(now, 12, self.msg), Reading(last_official, 8, command), {8: last_official}

        def advance(deadline):
            nonlocal now
            now = deadline

        def release():
            nonlocal released
            released = True
            return 0, {}

        obs.latest.side_effect = latest
        obs.remote.side_effect = lambda: (now, 0, 0, (0.0,) * 4)
        obs.gap_measurement.return_value = (1_000_000, [])
        query.read.return_value = dict(mode_code=0, fsm_code=0, fsm=4, mode=dict(name="ai"))
        query.switcher.ReleaseMode.side_effect = release
        model = VelocityModel(
            self.p, HERE.parent / "checkpoint_test/velocity-fullspeed-2b-step-001000/policy_velocity.onnx"
        )
        with ExitStack() as stack:
            for module in ("live", "robot_runtime", "robot_standing"):
                stack.enter_context(
                    patch("velocity_deployment." + module + ".monotonic_ns", side_effect=lambda: now)
                )
            stack.enter_context(patch.object(rt, "wait_until", side_effect=advance))
            publish = stack.enter_context(patch.object(rt, "MotorWriter"))
            with TemporaryDirectory(dir=HERE / "logs") as folder:
                self.assertEqual(live.shadow(obs, query, model, Path(folder)), (8, 12))
                report = json.loads((Path(folder) / "shadow.json").read_text())
                self.assertEqual(report["samples"], 600)
                query.switcher.ReleaseMode.assert_not_called()
                publish.assert_not_called()
            rt.release_for_takeover(obs, query, self.p, log, 8, 12)
            self.assertGreater(now - last_official, 40_000_000)
            query.switcher.ReleaseMode.assert_called_once()
            query.read.return_value["fsm"] = 3
            with self.assertRaises(RuntimeError):
                rt.release_for_takeover(obs, query, self.p, log, 8, 12)
            query.switcher.ReleaseMode.assert_called_once()

    def test_order_and_reconstructed_action(self):
        model = VelocityModel(
            self.p, HERE.parent / "checkpoint_test/velocity-fullspeed-2b-step-001000/policy_velocity.onnx"
        )
        first = model.action(self.state, self.base, self.gyro, np.zeros(3))
        expected = np.broadcast_to(-self.base[2], (10, 3))
        np.testing.assert_equal(model.obs[0, :30].reshape(10, 3), expected)
        model.record_position_target(self.p.offset + self.p.scale * 0.4)
        self.state[:, 1] = np.arange(29) * 0.15
        model.action(self.state, self.base, [0.2, 0.3, 0.4], [1, 2, 3])
        np.testing.assert_allclose(model.obs[0, 611:640], self.state[:, 1])
        np.testing.assert_allclose(model.obs[0, 901:930], 0.4)
        np.testing.assert_equal(model.obs[0, 640:901], np.zeros(261))
        np.testing.assert_equal(model.obs[0, -3:], [1, 2, 3])
        self.assertEqual(first.shape, (29,))

    def test_mock_dds(self):
        callbacks = {}
        current = multiprocessing.get_context("spawn").Value("i", 0)
        p = self.p

        class Subscriber:
            def __init__(self, name, kind):
                self.name = name

            def Init(self, callback):
                assert self.name == "rt/lowcmd"
                callbacks["command"] = callback

        class Writer:
            instance_handle = 77

            def write(self, message):
                message.sample_info = Box(publication_handle=self.instance_handle)
                callbacks["command"](message)

        modules = {
            "unitree_sdk2py.core.channel": Box(
                ChannelFactoryInitialize=lambda *_: None, ChannelSubscriber=Subscriber
            ),
            "unitree_sdk2py.idl.unitree_hg.msg.dds_": Box(LowCmd_=object, LowState_=object),
            "unitree_sdk2py.idl.default": Box(unitree_hg_msg_dds__LowCmd_=lowcmd),
            "unitree_sdk2py.utils.crc": Box(CRC=lambda: Box(Crc=lambda _: 17)),
            "cyclonedds.domain": Box(DomainParticipant=lambda _: object()),
            "cyclonedds.topic": Box(Topic=lambda *_: object()),
            "cyclonedds.pub": Box(DataWriter=lambda *_: Writer()),
        }
        with ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, modules))
            stack.enter_context(
                patch("velocity_deployment.process_observer.receive_feedback", mock_receive_feedback)
            )
            obs = stack.enter_context(ProcessObserver(current))
            seed = obs.latest()[0]
            since = monotonic_ns()
            writer = rt.MotorWriter(p.captured_mode)
            stack.callback(writer.close)
            live.confirm_enabled(obs, writer, p, self.hold, since, seed)
            state, echo, writers = obs.latest()
            self.assertEqual((state.handle, echo.handle, set(writers)), (12, 77, {77}))
            np.testing.assert_allclose(command_values(echo.message), self.hold)
            self.assertEqual(echo.message.crc, 17)
            self.assertEqual(obs.remote()[3], (0.25, -0.5, 0.5, 0.75))
            model = VelocityModel(
                p, HERE.parent / "checkpoint_test/velocity-fullspeed-2b-step-001000/policy_velocity.onnx"
            )
            model.action(self.state, self.base, self.gyro, [0, 0, 0])
            records = []

            def record(**row):
                records.append(row)
                if len(records) == 1:
                    current.value = MODEL_BUTTONS
                if len(records) == 4:
                    current.value = STOP_BUTTON

            log = Mock()
            log.frame.side_effect = record
            with patch.object(live, "schedule"), self.assertRaises(RemoteStopped):
                live.drive(
                    obs, writer, model, self.hold, since, 12, log, Box(disable_strafe=False), monotonic_ns()
                )
            self.assertTrue(any(row["phase"] == "HANDOVER" for row in records))
            self.assertGreater(records[-1]["inference_ms"], 0)
            for field in ("raw_stick", "target_vel_cmd", "smoothed_vel_cmd"):
                self.assertIn(field, records[-1])
            current.value = STOP_BUTTON
            deadline = monotonic_ns() + 100_000_000
            while not obs.remote()[2] and monotonic_ns() < deadline:
                sleep(0.001)
            current.value = 0
            with self.assertRaises(RemoteStopped):
                live.guarded_send(obs, writer, p, self.hold, since, 12)
            live.damp_exit(obs, writer, p, since, 12)
            frame = command_values(obs.latest()[1].message)
            np.testing.assert_equal(frame[:, 2:4], np.tile([0.0, 3.0], (29, 1)))
            obs.commands.commands_by_writer[78] = monotonic_ns()
            with self.assertRaisesRegex(RuntimeError, "其他电机"):
                live.damp_exit(obs, writer, p, since, 12)
        self.assertIsNone(writer.writer)

    def test_model_presets_and_switching(self):
        default_args = live.arguments([])
        self.assertEqual(default_args.model, live.MODEL_PRESETS[live.DEFAULT_MODEL_PRESET])
        switched = live.arguments(["--model", "unified-084k-5k", "--offline"])
        self.assertTrue(switched.offline)
        self.assertEqual(switched.model, live.MODEL_PRESETS["unified-084k-5k"])
        folder = live.MODEL_PRESETS["unified-084k-5k"].parent
        if folder.is_dir():
            self.assertEqual(live.arguments(["--model", str(folder)]).model, live.MODEL_PRESETS["unified-084k-5k"])
        listing = live.arguments(["--list-models"])
        self.assertTrue(listing.list_models)
