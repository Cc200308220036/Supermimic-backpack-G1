from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import Lock
from time import monotonic_ns
from zoneinfo import ZoneInfo
from collections import deque

import numpy as np

from .remote_control import STOP_BUTTON, decode_buttons, decode_stick

HERE = Path(__file__).resolve().parent
with np.load(HERE / "assets/standing.npz", allow_pickle=False) as data:
    NAMES = data["joint_names"].tolist()
COMMAND_FIELDS = ("q", "dq", "kp", "kd", "tau", "mode")
STATE_FIELDS = ("q", "dq", "tau_est", "mode")


def normalize_dds_handle(handle):
    return int(handle) % (1 << 64)


@dataclass(frozen=True)
class Reading:
    received_ns: int
    handle: int
    message: object


class Observer:
    def __init__(self, interface, *, receive_state=True, receive_command=True):
        from unitree_sdk2py.core.channel import (
            ChannelFactoryInitialize,
            ChannelSubscriber,
        )
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_

        if len(NAMES) != 29 or len(set(NAMES)) != 29:
            raise ValueError("站立模型应有 29 个不同的关节")
        ChannelFactoryInitialize(0, interface)
        self.lock = Lock()
        self.last_state = None
        self.remote_buttons = None
        self.remote_stop_ns = 0
        self.stick = None
        self.source_changed = False
        self.last_command = None
        self.commands_by_writer = {}
        self.state_gaps = deque(maxlen=512)
        self.state_gap_max_ns = 0
        if receive_state:
            self.state_channel = ChannelSubscriber("rt/lowstate", LowState_)
            self.state_channel.Init(self._state)
        if receive_command:
            self.command_channel = ChannelSubscriber("rt/lowcmd", LowCmd_)
            self.command_channel.Init(self._command)

    @staticmethod
    def _reading(message):
        handle = getattr(getattr(message, "sample_info", None), "publication_handle", 0)
        return Reading(monotonic_ns(), normalize_dds_handle(handle), message)

    def _state(self, message):
        reading = self._reading(message)
        buttons = decode_buttons(message.wireless_remote)
        with self.lock:
            if self.last_state is not None:
                gap = reading.received_ns - self.last_state.received_ns
                self.state_gap_max_ns = max(self.state_gap_max_ns, gap)
                if gap > 20_000_000:
                    self.state_gaps.append((reading.received_ns, gap))
                self.source_changed |= self.last_state.handle != reading.handle
            self.last_state = reading
            if buttons is not None and buttons & STOP_BUTTON and not (self.remote_buttons or 0) & STOP_BUTTON:
                self.remote_stop_ns = reading.received_ns
            self.remote_buttons = buttons
            self.stick = decode_stick(message.wireless_remote)

    def _command(self, message):
        reading = self._reading(message)
        with self.lock:
            self.last_command = reading
            self.commands_by_writer[reading.handle] = reading.received_ns

    def latest(self):
        with self.lock:
            return self.last_state, self.last_command, dict(self.commands_by_writer)

    def feedback(self):
        with self.lock:
            if self.source_changed:
                raise RuntimeError("反馈发布者已变化")
            return self.last_state, self.remote_buttons, self.remote_stop_ns, self.stick

    def remote(self):
        reading, buttons, stop_ns, stick = self.feedback()
        return reading.received_ns if reading else 0, buttons, stop_ns, stick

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


def motor_values(motors, fields):
    if len(motors) < len(NAMES):
        raise ValueError("电机消息中的关节数量不足")
    return np.array([[getattr(m, field) for field in fields] for m in motors[: len(NAMES)]])


def command_values(message):
    return motor_values(message.motor_cmd, COMMAND_FIELDS)


def extension_values(message):
    return np.array(
        [[getattr(motor, field) for field in COMMAND_FIELDS] for motor in message.motor_cmd[len(NAMES) :]]
    ).reshape(-1, len(COMMAND_FIELDS))


def state_values(message):
    decoded = getattr(message, "decoded_state_values", None)
    if decoded is not None:
        return decoded
    return motor_values(message.motor_state, STATE_FIELDS)


def run_folder(kind):
    parent = HERE / "logs"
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
