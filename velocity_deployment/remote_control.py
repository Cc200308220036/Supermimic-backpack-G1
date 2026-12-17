"""G1 遥控器的站立启动和停止输入。"""

import struct

import numpy as np


BUTTON_NAMES = (
    "R1",
    "L1",
    "START",
    "SELECT",
    "R2",
    "L2",
    "F1",
    "F2",
    "A",
    "B",
    "X",
    "Y",
    "上",
    "右",
    "下",
    "左",
)
START_BUTTONS = (1 << BUTTON_NAMES.index("F1")) | (1 << BUTTON_NAMES.index("Y"))
MODEL_BUTTONS = (1 << BUTTON_NAMES.index("R1")) | (1 << BUTTON_NAMES.index("A"))
STOP_BUTTON = 1 << BUTTON_NAMES.index("B")
OFFICIAL_DAMPING = STOP_BUTTON | (1 << BUTTON_NAMES.index("L2"))
START_HOLD_NS = 500_000_000


def decode_buttons(payload):
    if len(payload) != 40:
        return None
    return int(payload[2]) | (int(payload[3]) << 8)


def button_names(buttons):
    if buttons is None:
        return []
    return [name for bit, name in enumerate(BUTTON_NAMES) if buttons & (1 << bit)]


class RemoteStart:
    def __init__(self, buttons=START_BUTTONS, *, hold_ns=START_HOLD_NS):
        self.buttons = buttons
        self.hold_ns = hold_ns
        self.reset()

    def reset(self):
        self.released = False
        self.hold_start_ns = None

    def update(self, received_ns, buttons):
        if buttons is None or buttons & ~self.buttons:
            self.reset()
            return False
        if buttons == 0:
            self.reset()
            self.released = True
            return False
        if not self.released:
            return False
        if buttons != self.buttons:
            self.hold_start_ns = None
            return False
        if self.hold_start_ns is None:
            self.hold_start_ns = received_ns
        if received_ns - self.hold_start_ns >= self.hold_ns:
            self.reset()
            return True
        return False


class RemoteStopped(Exception):
    pass


def decode_stick(payload):
    if len(payload) != 40:
        return None
    lx, rx, ry, _, ly = struct.unpack_from("<5f", bytes(payload), 4)
    return (lx, ly, rx, ry)


class VelocityCommand:
    def __init__(self, config, disable_strafe=False):
        self.deadzone = config["deadzone"]
        self.signs = np.asarray(config["polarity"])
        self.bounds = np.asarray(config["velocity_bounds"])
        if (
            not 0 <= self.deadzone < 1
            or self.signs.shape != (3,)
            or not np.isin(self.signs, [-1, 1]).all()
            or self.bounds.shape != (3, 2)
            or not np.isfinite(self.bounds).all()
            or np.any(self.bounds[:, 0] > 0)
            or np.any(self.bounds[:, 1] < 0)
        ):
            raise ValueError("摇杆配置有误")
        self.disable_strafe = disable_strafe
        self.target = np.zeros(3)
        self.current = np.zeros(3)

    def mapped(self, stick):
        axes = np.asarray(stick, dtype=float)
        if axes.shape != (4,) or not np.isfinite(axes).all() or np.max(np.abs(axes)) > 1.001:
            raise ValueError("摇杆数据无效")
        axes = axes[[1, 0, 2]] * self.signs
        value = np.sign(axes) * np.clip((abs(axes) - self.deadzone) / (1 - self.deadzone), 0, 1)
        result = value * np.where(value < 0, -self.bounds[:, 0], self.bounds[:, 1])
        if self.disable_strafe:
            result[1] = 0
        return result

    def update(self, stick, walking, dt):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("控制步长需要有限正数")
        self.target[:] = self.mapped(stick)
        if walking:
            delta = self.target - self.current
            # 已有速度模型的 0.5 m/s 停车轨迹使用两秒回中。
            rate = 0.25 if self.target[:2] @ self.target[:2] < self.current[:2] @ self.current[:2] else 1.0
            self.current[:2] += delta[:2] * min(1, rate * dt / max(1e-12, np.linalg.norm(delta[:2])))
            self.current[2] += np.clip(delta[2], -1.5 * dt, 1.5 * dt)
        else:
            self.target.fill(0)
            self.current.fill(0)
        return self.current.copy()
