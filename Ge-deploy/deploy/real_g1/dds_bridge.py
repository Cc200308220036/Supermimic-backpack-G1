"""Unitree SDK2 Python (unitree_hg / CycloneDDS) communication bridge for G1 29-DoF."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RobotStateSnapshot:
    q_sdk: np.ndarray           # (29,) float32 joint positions [rad]
    dq_sdk: np.ndarray          # (29,) float32 joint velocities [rad/s]
    quat_wxyz: np.ndarray       # (4,)  float64 pelvis IMU quaternion [w, x, y, z]
    gyro_pelvis: np.ndarray     # (3,)  float32 pelvis IMU angular velocity [rad/s]
    mode_machine: int
    wireless_remote: bytes
    recv_time: float


class G1DDSBridge:
    """Thread-safe rt/lowstate subscriber and rt/lowcmd publisher for Unitree G1 29-DoF."""

    def __init__(
        self,
        net_iface: str,
        *,
        domain_id: int = 0,
        dry_run: bool = False,
        cmd_hz: float = 200.0,
    ) -> None:
        try:
            from unitree_sdk2py.core.channel import (
                ChannelFactoryInitialize,
                ChannelPublisher,
                ChannelSubscriber,
            )
            from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
            from unitree_sdk2py.utils.crc import CRC
        except ImportError as exc:
            raise RuntimeError(
                "unitree_sdk2py is not installed in this Python environment. "
                "Install it on Ubuntu / G1 PC2 via `pip install -e unitree_sdk2_python`."
            ) from exc

        self.net_iface = net_iface
        self.domain_id = domain_id
        self.dry_run = dry_run
        self.cmd_dt = 1.0 / max(float(cmd_hz), 1.0)

        ChannelFactoryInitialize(domain_id, net_iface)

        self._lock = threading.Lock()
        self._state: RobotStateSnapshot | None = None
        self._mode_machine: int = 0

        self._sub = ChannelSubscriber("rt/lowstate", LowState_)
        self._sub.Init(self._on_low_state, 10)

        self._cmd_lock = threading.Lock()
        self._publish_lock = threading.Lock()
        self._cmd_active = False
        self._target_q = np.zeros(29, dtype=np.float32)
        self._kp = np.zeros(29, dtype=np.float32)
        self._kd = np.zeros(29, dtype=np.float32)
        self._motor_enable = False

        self._pub = None
        self._low_cmd = None
        self._crc = None
        self._stop_event = threading.Event()
        self._pub_thread: threading.Thread | None = None

        if not self.dry_run:
            self._pub = ChannelPublisher("rt/lowcmd", LowCmd_)
            self._pub.Init()
            self._low_cmd = unitree_hg_msg_dds__LowCmd_()
            self._crc = CRC()
            self._pub_thread = threading.Thread(target=self._publish_loop, name="g1_lowcmd_pub", daemon=True)
            self._pub_thread.start()

    def release_high_level_mode(self, timeout_s: float = 5.0, max_retries: int = 5) -> None:
        """Stop G1 built-in high-level sport controller so it does not fight rt/lowcmd."""
        if self.dry_run:
            return
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient

        msc = MotionSwitcherClient()
        msc.SetTimeout(timeout_s)
        msc.Init()
        for attempt in range(max_retries):
            status, result = msc.CheckMode()
            active_name = result.get("name", "") if isinstance(result, dict) else ""
            if not active_name:
                print("[DDS] High-level motion mode already released.")
                return
            print(f"[DDS] Releasing active high-level mode {active_name!r} (attempt {attempt + 1}/{max_retries})...")
            code = msc.ReleaseMode()
            print(f"[DDS] ReleaseMode returned code={code} (check status={status})")
            time.sleep(1.0)
        status, result = msc.CheckMode()
        active_name = result.get("name", "") if isinstance(result, dict) else ""
        if active_name:
            raise RuntimeError(
                f"Failed to release G1 high-level mode {active_name!r}. "
                "Switch robot into debug/damping mode manually via remote/App before retrying."
            )

    def _on_low_state(self, msg) -> None:
        q = np.array([msg.motor_state[i].q for i in range(29)], dtype=np.float32)
        dq = np.array([msg.motor_state[i].dq for i in range(29)], dtype=np.float32)
        quat = np.array(msg.imu_state.quaternion, dtype=np.float64)
        gyro = np.array(msg.imu_state.gyroscope, dtype=np.float32)
        remote = bytes(msg.wireless_remote)
        now = time.monotonic()
        snap = RobotStateSnapshot(
            q_sdk=q,
            dq_sdk=dq,
            quat_wxyz=quat,
            gyro_pelvis=gyro,
            mode_machine=int(msg.mode_machine),
            wireless_remote=remote,
            recv_time=now,
        )
        with self._lock:
            self._state = snap
            if snap.mode_machine != 0:
                self._mode_machine = snap.mode_machine

    def wait_for_state(self, timeout_s: float = 10.0) -> RobotStateSnapshot:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            snap = self.get_state()
            if snap is not None:
                return snap
            time.sleep(0.02)
        raise TimeoutError(
            f"No rt/lowstate received on interface {self.net_iface!r} (domain_id={self.domain_id}) "
            f"within {timeout_s:.1f}s."
        )

    def get_state(self) -> RobotStateSnapshot | None:
        with self._lock:
            return self._state

    def state_age_s(self) -> float:
        snap = self.get_state()
        if snap is None:
            return float("inf")
        return time.monotonic() - snap.recv_time

    def _write_once(self) -> None:
        if self.dry_run or self._pub is None or self._low_cmd is None or self._crc is None:
            return
        # Immediate and periodic sends share the mutable message and CRC helper.
        # Take the snapshot inside this lock so a waiting send reads the latest command.
        with self._publish_lock:
            with self._cmd_lock:
                if not self._cmd_active:
                    return
                q = self._target_q.copy()
                kp = self._kp.copy()
                kd = self._kd.copy()
                enable = self._motor_enable
            with self._lock:
                mode_machine = self._mode_machine

            cmd = self._low_cmd
            cmd.mode_pr = 0  # PR mode (pitch/roll ankle representation matching URDF)
            cmd.mode_machine = mode_machine
            motor_mode = 1 if enable else 0
            for i in range(29):
                mc = cmd.motor_cmd[i]
                mc.mode = motor_mode
                mc.q = float(q[i])
                mc.dq = 0.0
                mc.kp = float(kp[i])
                mc.kd = float(kd[i])
                mc.tau = 0.0
            cmd.crc = self._crc.Crc(cmd)
            self._pub.Write(cmd)

    def _publish_loop(self) -> None:
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            self._write_once()
            remaining = self.cmd_dt - (time.perf_counter() - t0)
            if remaining > 0.0:
                time.sleep(remaining)

    def set_position_command(self, target_q_sdk: np.ndarray, kp_sdk: np.ndarray, kd_sdk: np.ndarray) -> None:
        if self.dry_run:
            return
        with self._cmd_lock:
            self._target_q[:] = target_q_sdk
            self._kp[:] = kp_sdk
            self._kd[:] = kd_sdk
            self._motor_enable = True
            self._cmd_active = True
        self._write_once()

    def set_damping(self, kd: float = 5.0) -> None:
        if self.dry_run:
            return
        with self._cmd_lock:
            self._target_q.fill(0.0)
            self._kp.fill(0.0)
            self._kd.fill(float(kd))
            self._motor_enable = True
            self._cmd_active = True
        self._write_once()

    def set_passive(self) -> None:
        if self.dry_run:
            return
        with self._cmd_lock:
            self._target_q.fill(0.0)
            self._kp.fill(0.0)
            self._kd.fill(0.0)
            self._motor_enable = False
            self._cmd_active = True
        self._write_once()

    def close(self, *, damping_kd: float = 5.0, damping_hold_s: float = 0.2) -> None:
        if not self.dry_run:
            self.set_damping(kd=damping_kd)
            time.sleep(damping_hold_s)
        self._stop_event.set()
        if self._pub_thread is not None:
            self._pub_thread.join(timeout=1.0)
