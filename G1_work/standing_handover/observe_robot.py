"""Subscribe to the G1 command and feedback topics and record standing data."""

import argparse
import csv
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime
import gc
import json
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic_ns, sleep
from zoneinfo import ZoneInfo

import numpy as np

if __package__:
    from .remote_control import OFFICIAL_DAMPING, STOP_BUTTON, decode_buttons
else:
    from remote_control import OFFICIAL_DAMPING, STOP_BUTTON, decode_buttons


HERE = Path(__file__).resolve().parent
NAMES = json.loads((HERE / "locked_standing.json").read_text())["joint_names"]
COMMAND_FIELDS = ("q", "dq", "kp", "kd", "tau", "mode")
STATE_FIELDS = ("q", "dq", "tau_est", "mode")


def normalize_dds_handle(handle):
    return int(handle) % (1 << 64)


@dataclass(frozen=True)
class Reading:
    received_ns: int
    handle: int
    message: object
    published_ns: int | None = None

    @property
    def freshness_ns(self):
        return self.received_ns if self.published_ns is None else self.published_ns


class Observer:
    def __init__(self, interface):
        from cyclonedds.core import InstanceState, Policy, Qos, ReadCondition, SampleState, ViewState
        from cyclonedds.domain import DomainParticipant
        from cyclonedds.sub import DataReader
        from cyclonedds.topic import Topic
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_

        if len(NAMES) != 29 or len(set(NAMES)) != 29:
            raise ValueError("站立模型应有 29 个不同的关节")
        ChannelFactoryInitialize(0, interface)
        self.lock = Lock()
        self.last_state = None
        self.remote_buttons = None
        self.remote_stop_ns = 0
        self.official_damping_requested = False
        self.last_command = None
        self.commands_by_writer = {}
        self.state_gaps = []
        self.state_gap_max_ns = 0
        self.recording = None
        self.drive_states = None
        self.state_clock_offsets = {}
        participant = DomainParticipant(0)
        readers = []
        # 在独立线程解码，避免 Python 回调占用数据分发服务的接收线程。
        for name, message_type, depth, handler in (
            ("rt/lowstate", LowState_, 1, self._state),
            ("rt/lowcmd", LowCmd_, 32, self._command),
        ):
            topic = Topic(participant, name, message_type)
            settings = [Policy.History.KeepLast(depth), Policy.Reliability.BestEffort]
            if name == "rt/lowcmd":
                settings.append(Policy.IgnoreLocal.Process)
            reader = DataReader(participant, topic, Qos(*settings))
            condition = ReadCondition(reader, SampleState.NotRead | ViewState.Any | InstanceState.Alive)
            readers.append((reader, condition, depth, handler))
        self.stopped = Event()
        self.worker = Thread(target=self._read_messages, args=(readers,), name="g1-feedback", daemon=True)
        self.worker.start()

    def _read_messages(self, readers):
        while not self.stopped.is_set():
            next_read_ns = monotonic_ns() + 2_000_000
            for reader, condition, depth, handler in readers:
                if condition.triggered:
                    for message in reader.take(depth, condition=condition):
                        handler(message)
            # 以 2 毫秒间隔取最新反馈，给 20 毫秒的控制周期留出解码时间。
            self.stopped.wait(max(0, next_read_ns - monotonic_ns()) / 1e9)

    def close(self):
        self.stopped.set()
        self.worker.join()

    @staticmethod
    def _reading(message):
        handle = getattr(getattr(message, "sample_info", None), "publication_handle", 0)
        return Reading(monotonic_ns(), normalize_dds_handle(handle), message)

    def _state(self, message):
        reading = self._reading(message)
        published = getattr(getattr(message, "sample_info", None), "source_timestamp", 0)
        if published > 0:
            difference = reading.received_ns - published
            offset = min(difference, self.state_clock_offsets.get(reading.handle, difference))
            self.state_clock_offsets[reading.handle] = offset
            reading = Reading(reading.received_ns, reading.handle, message, published + offset)
        buttons = decode_buttons(message.wireless_remote)
        with self.lock:
            if self.last_state is not None:
                gap = reading.received_ns - self.last_state.received_ns
                self.state_gap_max_ns = max(self.state_gap_max_ns, gap)
                if gap > 20_000_000:
                    self.state_gaps.append((reading.received_ns, gap))
            self.last_state = reading
            if (
                buttons is not None
                and buttons & STOP_BUTTON
                and not (self.remote_buttons or 0) & STOP_BUTTON
            ):
                self.remote_stop_ns = reading.received_ns
            if buttons is not None and buttons & OFFICIAL_DAMPING == OFFICIAL_DAMPING:
                self.official_damping_requested = True
            self.remote_buttons = buttons
            if self.recording is not None:
                self.recording[0].append(reading)
            if self.drive_states is not None and len(self.drive_states) < 6000:
                self.drive_states.append(reading)

    def _command(self, message):
        reading = self._reading(message)
        with self.lock:
            self.last_command = reading
            self.commands_by_writer[reading.handle] = reading.received_ns
            if self.recording is not None:
                self.recording[1].append(reading)

    def latest(self):
        with self.lock:
            return self.last_state, self.last_command, dict(self.commands_by_writer)

    def feedback(self):
        with self.lock:
            return self.last_state, self.remote_buttons, self.remote_stop_ns

    def remote(self):
        with self.lock:
            received_ns = (
                self.last_state.freshness_ns if self.last_state is not None else 0
            )
            return received_ns, self.remote_buttons, self.remote_stop_ns

    def damping_requested(self):
        with self.lock:
            return self.official_damping_requested

    def gaps_since(self, since_ns):
        with self.lock:
            return [(time, gap) for time, gap in self.state_gaps if time >= since_ns]

    def reset_gap_measurement(self):
        with self.lock:
            self.state_gaps.clear()
            self.state_gap_max_ns = 0

    def gap_measurement(self):
        with self.lock:
            return self.state_gap_max_ns, list(self.state_gaps)

    def capture(self, seconds):
        # 完整报文只在有限采集期内保留，避免期间周期性扫描整批报文对象。
        restore_gc = gc.isenabled()
        if restore_gc:
            gc.disable()
        with self.lock:
            self.recording = ([], [])
        try:
            sleep(seconds)
        finally:
            with self.lock:
                readings, self.recording = self.recording, None
            if restore_gc:
                gc.enable()
        return readings

    @contextmanager
    def record_drive_feedback(self, folder):
        with self.lock:
            self.drive_states = []
        try:
            yield
        finally:
            with self.lock:
                states, self.drive_states = self.drive_states, None
            if states:
                np.savez_compressed(
                    folder / "drive_feedback.npz",
                    state_received_ns=np.array([s.received_ns for s in states], dtype=np.int64),
                    dds_source_timestamp_ns=np.array(
                        [getattr(s.message.sample_info, "source_timestamp", 0) for s in states],
                        dtype=np.int64,
                    ),
                    tick=np.array([s.message.tick for s in states], dtype=np.uint32),
                    publisher=np.array([s.handle for s in states], dtype=np.uint64),
                    state=np.stack([state_values(s.message) for s in states]),
                    joint_names=NAMES,
                    feedback_fields=STATE_FIELDS,
                    **imu_values(states),
                )


def motor_values(motors, fields):
    if len(motors) < len(NAMES):
        raise ValueError("电机消息中的关节数量不足")
    return np.array(
        [[getattr(m, field) for field in fields] for m in motors[: len(NAMES)]]
    )


def command_values(message):
    return motor_values(message.motor_cmd, COMMAND_FIELDS)


def extension_values(message):
    return np.array(
        [
            [getattr(motor, field) for field in COMMAND_FIELDS]
            for motor in message.motor_cmd[len(NAMES) :]
        ]
    ).reshape(-1, len(COMMAND_FIELDS))


def state_values(message):
    return motor_values(message.motor_state, STATE_FIELDS)


def imu_values(states):
    sensors = [state.message.imu_state for state in states]
    return {
        "imu": np.array([np.r_[sensor.quaternion, sensor.gyroscope, sensor.rpy] for sensor in sensors]),
        "imu_accelerometer": np.array([sensor.accelerometer for sensor in sensors]),
    }


def run_folder(kind):
    parent = HERE / "runs"
    parent.mkdir(mode=0o700, exist_ok=True)
    tag = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%dT%H%M%S.%f%z")
    folder = parent / f"{tag}-{kind}"
    folder.mkdir(mode=0o700)
    return folder


def motion_switcher():
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import (
        MotionSwitcherClient,
    )

    client = MotionSwitcherClient()
    client.SetTimeout(1.0)
    client.Init()
    return client


class ModeQuery:
    def __init__(self):
        from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient

        self.switcher = motion_switcher()
        self.loco = LocoClient()
        self.loco.SetTimeout(1.0)
        self.loco.Init()

    def read(self):
        mode_code, mode = self.switcher.CheckMode()
        fsm_code, fsm = self.loco.GetFsmId()
        retries = []
        if mode_code == 3104:
            retries.append("CheckMode")
            mode_code, mode = self.switcher.CheckMode()
        if fsm_code == 3104:
            retries.append("GetFsmId")
            fsm_code, fsm = self.loco.GetFsmId()
        return {
            "mode_code": mode_code,
            "mode": mode,
            "fsm_code": fsm_code,
            "fsm": fsm,
            "retried": retries,
        }


def save_capture(folder, states, commands, before, after):
    if not states or not commands:
        raise RuntimeError("采集需要同时收到电机指令和反馈")
    feedback = np.stack([state_values(s.message) for s in states])
    motor_command = np.stack([command_values(c.message) for c in commands])
    command_extension = np.stack([extension_values(c.message) for c in commands])
    state_time = np.array([s.received_ns for s in states], dtype=np.int64)
    cmd_time = np.array([c.received_ns for c in commands], dtype=np.int64)
    cmd_writer = np.array([c.handle for c in commands], dtype=np.uint64)
    np.savez_compressed(
        folder / "joints.npz",
        joint_names=NAMES,
        feedback_fields=STATE_FIELDS,
        command_fields=COMMAND_FIELDS,
        state=feedback,
        command=motor_command,
        command_extension=command_extension,
        state_received_ns=state_time,
        command_received_ns=cmd_time,
        tick=[s.message.tick for s in states],
        commander=cmd_writer,
        state_mode=[[s.message.mode_machine, s.message.mode_pr] for s in states],
        command_mode=[[c.message.mode_machine, c.message.mode_pr] for c in commands],
        **imu_values(states),
    )
    with (folder / "joint_commands.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(
            [
                "slot",
                "joint_name",
                *COMMAND_FIELDS,
                "measured_q",
                "measured_dq",
                "measured_tau",
            ]
        )
        for i, name in enumerate(NAMES):
            writer.writerow(
                [i, name, *motor_command[-1, i], *np.median(feedback[:, i, :3], axis=0)]
            )
    summary = {
        "before": before,
        "after": after,
        "states": len(states),
        "commands": len(commands),
        "publishers": np.unique(cmd_writer).tolist(),
        "state_max_gap_ms": float(np.diff(state_time).max(initial=0) / 1e6),
        "command_max_gap_ms": float(np.diff(cmd_time).max(initial=0) / 1e6),
        "target_max_span_rad": float(np.ptp(motor_command[:, :, 0], axis=0).max()),
        "gain_max_span": float(np.ptp(motor_command[:, :, 2:4], axis=0).max()),
        "extended_command_last": command_extension[-1].tolist(),
        "extended_command_max_span": float(
            np.ptp(command_extension, axis=0).max(initial=0)
        ),
        "joint_max_span_rad": float(np.ptp(feedback[:, :, 0], axis=0).max()),
    }
    (folder / "capture.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    if any(status["fsm_code"] != 0 or status["fsm"] != 4 for status in (before, after)):
        raise RuntimeError(f"采样期间没有确认官方锁定站立。数据已保存到 {folder}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", required=True)
    args = parser.parse_args()
    folder = run_folder("locked")
    with closing(Observer(args.interface)) as observer:
        query = ModeQuery()
        before = query.read()
        states, commands = observer.capture(6.0)
        summary = save_capture(folder, states, commands, before, query.read())
    print(folder, flush=True)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
