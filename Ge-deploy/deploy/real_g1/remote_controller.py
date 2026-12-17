"""Unitree wireless_remote (40-byte xRockerBtnDataStruct) parser and edge-trigger helpers."""

from __future__ import annotations

import struct
from typing import Iterable


class KeyMap:
    R1 = 0
    L1 = 1
    start = 2
    select = 3
    R2 = 4
    L2 = 5
    F1 = 6
    F2 = 7
    A = 8
    B = 9
    X = 10
    Y = 11
    up = 12
    right = 13
    down = 14
    left = 15

    NAMES: dict[int, str] = {
        R1: "R1",
        L1: "L1",
        start: "start",
        select: "select",
        R2: "R2",
        L2: "L2",
        F1: "F1",
        F2: "F2",
        A: "A",
        B: "B",
        X: "X",
        Y: "Y",
        up: "up",
        right: "right",
        down: "down",
        left: "left",
    }


class RemoteController:
    """Decode `LowState_.wireless_remote` and provide rising-edge & combo button detection."""

    def __init__(self) -> None:
        self.lx: float = 0.0
        self.ly: float = 0.0
        self.rx: float = 0.0
        self.ry: float = 0.0
        self.l2_analog: float = 0.0
        self.button: list[int] = [0] * 16
        self._prev_button: list[int] = [0] * 16

    def update(self, raw_bytes: bytes | bytearray | Iterable[int]) -> None:
        buf = bytes(raw_bytes)
        if len(buf) < 24:
            return
        self._prev_button = self.button.copy()
        keys = struct.unpack("<H", buf[2:4])[0]
        for i in range(16):
            self.button[i] = (keys >> i) & 1
        self.lx = struct.unpack("<f", buf[4:8])[0]
        self.rx = struct.unpack("<f", buf[8:12])[0]
        self.ry = struct.unpack("<f", buf[12:16])[0]
        self.l2_analog = struct.unpack("<f", buf[16:20])[0]
        self.ly = struct.unpack("<f", buf[20:24])[0]

    def pressed(self, key: int) -> bool:
        return bool(self.button[key])

    def rising_edge(self, key: int) -> bool:
        return bool(self.button[key] == 1 and self._prev_button[key] == 0)

    def combo_pressed(self, *keys: int) -> bool:
        return all(self.button[k] == 1 for k in keys)

    def active_names(self) -> list[str]:
        return [KeyMap.NAMES[i] for i in range(16) if self.button[i]]
