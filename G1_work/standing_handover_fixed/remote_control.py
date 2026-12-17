"""G1 遥控器的站立启动和停止输入。"""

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
