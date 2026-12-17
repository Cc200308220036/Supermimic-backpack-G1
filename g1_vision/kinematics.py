"""Unitree G1 29-DoF kinematics for head camera -> torso -> pelvis coordinate conversion."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Sequence

import numpy as np

# Unitree G1 29-DoF rev 1.0 URDF fixed/kinematic parameters:
# pelvis -> waist_yaw_joint (axis Z) -> waist_roll_joint (xyz, axis X) -> waist_pitch_joint (axis Y) -> torso_link
WAIST_ROLL_ORIGIN = (-0.0039635, 0.0, 0.044)

# torso_link -> d435_link (fixed mount in g1.urdf)
TORSO_D435_XYZ = (0.0576235, 0.01753, 0.42987)
D435_PITCH_RAD = 0.8307767239493009  # 47.600 deg downward pitch about +Y

# rt/lowstate motor indices for G1 29-DoF waist joints
WAIST_YAW_IDX = 12
WAIST_ROLL_IDX = 13
WAIST_PITCH_IDX = 14

# Optical frame (+X right, +Y down, +Z forward) expressed in d435_link (+X forward, +Y left, +Z up):
# p_d435 = R_D435_TO_OPTICAL @ p_opt = [z_opt, -x_opt, -y_opt]
R_D435_TO_OPTICAL = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)

_DDS_INITIALIZED_IFACE: str | None = None


@dataclass(frozen=True)
class WaistState:
    yaw_rad: float
    roll_rad: float
    pitch_rad: float
    imu_rpy_rad: tuple[float, float, float] | None = None
    mode_machine: int | None = None
    timestamp: float = 0.0
    source: str = "live"

    @property
    def deg(self) -> tuple[float, float, float]:
        return (
            math.degrees(self.yaw_rad),
            math.degrees(self.roll_rad),
            math.degrees(self.pitch_rad),
        )


@dataclass(frozen=True)
class TransformResult:
    camera_optical_xyz: tuple[float, float, float]
    d435_link_xyz: tuple[float, float, float]
    torso_link_xyz: tuple[float, float, float]
    pelvis_xyz: tuple[float, float, float]
    pelvis_zero_waist_xyz: tuple[float, float, float]
    camera_origin_in_pelvis_xyz: tuple[float, float, float]
    waist: WaistState
    T_pelvis_to_optical: np.ndarray


@dataclass(frozen=True)
class AnchorTransformResult:
    """3D target transformed into the R1+Y horizontal anchor pelvis frame (+X fwd, +Y left, +Z vertical up)."""

    camera_optical_xyz: tuple[float, float, float]
    d435_link_xyz: tuple[float, float, float]
    torso_link_xyz: tuple[float, float, float]
    pelvis_body_xyz: tuple[float, float, float]
    anchor_horiz_xyz: tuple[float, float, float]
    camera_origin_in_anchor_horiz_xyz: tuple[float, float, float]
    waist_deg: tuple[float, float, float]
    anchor_yaw_deg: float
    pelvis_roll_deg: float
    pelvis_pitch_deg: float
    T_anchor_horiz_to_optical: np.ndarray


def _rx(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _ry(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rz(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _make_T(R: np.ndarray, t: Sequence[float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=np.float64)
    return T


def d435_to_optical_matrix(
    optical_offset_in_d435: Sequence[float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """4x4 transform T_{d435 <- optical}."""
    return _make_T(R_D435_TO_OPTICAL, optical_offset_in_d435)


def torso_to_d435_matrix(
    xyz: Sequence[float] = TORSO_D435_XYZ,
    pitch_rad: float = D435_PITCH_RAD,
) -> np.ndarray:
    """4x4 transform T_{torso <- d435} from G1 29-DoF URDF."""
    return _make_T(_ry(pitch_rad), xyz)


def pelvis_to_torso_matrix(
    waist_yaw: float = 0.0,
    waist_roll: float = 0.0,
    waist_pitch: float = 0.0,
) -> np.ndarray:
    """4x4 transform T_{pelvis <- torso} through waist yaw -> roll -> pitch."""
    t_yaw = _make_T(_rz(waist_yaw), (0.0, 0.0, 0.0))
    t_roll = _make_T(_rx(waist_roll), WAIST_ROLL_ORIGIN)
    t_pitch = _make_T(_ry(waist_pitch), (0.0, 0.0, 0.0))
    return t_yaw @ t_roll @ t_pitch


def pelvis_to_optical_matrix(
    waist: WaistState,
    optical_offset_in_d435: Sequence[float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """4x4 transform T_{pelvis <- camera_optical}."""
    t_pt = pelvis_to_torso_matrix(waist.yaw_rad, waist.roll_rad, waist.pitch_rad)
    t_td = torso_to_d435_matrix()
    t_do = d435_to_optical_matrix(optical_offset_in_d435)
    return t_pt @ t_td @ t_do


def transform_camera_point(
    point_optical_xyz: Sequence[float],
    waist: WaistState,
    optical_offset_in_d435: Sequence[float] = (0.0, 0.0, 0.0),
) -> TransformResult:
    """Convert a 3D point from camera optical frame into d435_link, torso_link, and pelvis frames."""
    p_opt_h = np.array(
        [float(point_optical_xyz[0]), float(point_optical_xyz[1]), float(point_optical_xyz[2]), 1.0],
        dtype=np.float64,
    )
    t_do = d435_to_optical_matrix(optical_offset_in_d435)
    t_td = torso_to_d435_matrix()
    t_pt_live = pelvis_to_torso_matrix(waist.yaw_rad, waist.roll_rad, waist.pitch_rad)
    t_pt_zero = pelvis_to_torso_matrix(0.0, 0.0, 0.0)

    t_to = t_td @ t_do
    t_po_live = t_pt_live @ t_to
    t_po_zero = t_pt_zero @ t_to

    p_d435 = (t_do @ p_opt_h)[:3]
    p_torso = (t_to @ p_opt_h)[:3]
    p_pelvis = (t_po_live @ p_opt_h)[:3]
    p_pelvis_zero = (t_po_zero @ p_opt_h)[:3]
    cam_origin_pelvis = t_po_live[:3, 3]

    return TransformResult(
        camera_optical_xyz=(float(p_opt_h[0]), float(p_opt_h[1]), float(p_opt_h[2])),
        d435_link_xyz=(float(p_d435[0]), float(p_d435[1]), float(p_d435[2])),
        torso_link_xyz=(float(p_torso[0]), float(p_torso[1]), float(p_torso[2])),
        pelvis_xyz=(float(p_pelvis[0]), float(p_pelvis[1]), float(p_pelvis[2])),
        pelvis_zero_waist_xyz=(
            float(p_pelvis_zero[0]),
            float(p_pelvis_zero[1]),
            float(p_pelvis_zero[2]),
        ),
        camera_origin_in_pelvis_xyz=(
            float(cam_origin_pelvis[0]),
            float(cam_origin_pelvis[1]),
            float(cam_origin_pelvis[2]),
        ),
        waist=waist,
        T_pelvis_to_optical=t_po_live,
    )


def rotate_normal_to_pelvis(
    normal_optical: Sequence[float],
    waist: WaistState,
) -> tuple[tuple[float, float, float], float, float | None]:
    """Rotate a unit normal vector from optical frame to pelvis (and gravity-leveled frame if IMU available)."""
    n_opt = np.asarray(normal_optical, dtype=np.float64)
    t_po = pelvis_to_optical_matrix(waist)
    n_pelvis = t_po[:3, :3] @ n_opt
    n_pelvis /= np.linalg.norm(n_pelvis) + 1e-12
    pelvis_tilt_deg = math.degrees(math.asin(max(-1.0, min(1.0, float(n_pelvis[2])))))

    world_tilt_deg: float | None = None
    if waist.imu_rpy_rad is not None:
        r, p, _ = waist.imu_rpy_rad
        n_world = (_ry(p) @ _rx(r)) @ n_pelvis
        n_world /= np.linalg.norm(n_world) + 1e-12
        world_tilt_deg = math.degrees(math.asin(max(-1.0, min(1.0, float(n_world[2])))))

    return (
        (float(n_pelvis[0]), float(n_pelvis[1]), float(n_pelvis[2])),
        pelvis_tilt_deg,
        world_tilt_deg,
    )


def pelvis_body_to_anchor_horiz_rotation(anchor_base: np.ndarray) -> tuple[np.ndarray, float]:
    """Return (R_{anchor_horiz <- pelvis_body}, anchor_yaw_rad) removing world yaw while preserving tilt leveling."""
    base = np.asarray(anchor_base, dtype=np.float64)
    if base.shape != (3, 3) or not np.isfinite(base).all():
        raise ValueError("anchor_base must be a finite 3x3 rotation matrix")
    yaw = math.atan2(float(base[1, 0]), float(base[0, 0]))
    return _rz(-yaw) @ base, yaw


def transform_camera_point_to_anchor_horiz(
    point_optical_xyz: Sequence[float],
    anchor_q: Sequence[float],
    anchor_base: np.ndarray,
    optical_offset_in_d435: Sequence[float] = (0.0, 0.0, 0.0),
) -> AnchorTransformResult:
    """Convert camera optical 3D point directly into R1+Y horizontal anchor pelvis frame (no DDS required)."""
    q = np.asarray(anchor_q, dtype=np.float64)
    if q.ndim != 1 or q.size <= WAIST_PITCH_IDX or not np.isfinite(q).all():
        raise ValueError("anchor_q must contain at least 15 finite joint angles (G1 29-DoF ordering)")

    r_hp, yaw = pelvis_body_to_anchor_horiz_rotation(anchor_base)
    waist = WaistState(
        yaw_rad=float(q[WAIST_YAW_IDX]),
        roll_rad=float(q[WAIST_ROLL_IDX]),
        pitch_rad=float(q[WAIST_PITCH_IDX]),
        source="anchor_q",
    )
    body_res = transform_camera_point(
        point_optical_xyz, waist, optical_offset_in_d435=optical_offset_in_d435
    )
    t_hp = _make_T(r_hp, (0.0, 0.0, 0.0))
    t_ho = t_hp @ body_res.T_pelvis_to_optical

    p_opt_h = np.array(
        [float(point_optical_xyz[0]), float(point_optical_xyz[1]), float(point_optical_xyz[2]), 1.0],
        dtype=np.float64,
    )
    p_horiz = (t_ho @ p_opt_h)[:3]
    cam_origin_horiz = t_ho[:3, 3]

    pitch_deg = math.degrees(math.asin(max(-1.0, min(1.0, float(-r_hp[2, 0])))))
    roll_deg = math.degrees(math.atan2(float(r_hp[2, 1]), float(r_hp[2, 2])))

    return AnchorTransformResult(
        camera_optical_xyz=body_res.camera_optical_xyz,
        d435_link_xyz=body_res.d435_link_xyz,
        torso_link_xyz=body_res.torso_link_xyz,
        pelvis_body_xyz=body_res.pelvis_xyz,
        anchor_horiz_xyz=(float(p_horiz[0]), float(p_horiz[1]), float(p_horiz[2])),
        camera_origin_in_anchor_horiz_xyz=(
            float(cam_origin_horiz[0]),
            float(cam_origin_horiz[1]),
            float(cam_origin_horiz[2]),
        ),
        waist_deg=waist.deg,
        anchor_yaw_deg=math.degrees(yaw),
        pelvis_roll_deg=roll_deg,
        pelvis_pitch_deg=pitch_deg,
        T_anchor_horiz_to_optical=t_ho,
    )


def rotate_normal_to_anchor_horiz(
    normal_optical: Sequence[float],
    anchor_q: Sequence[float],
    anchor_base: np.ndarray,
) -> tuple[tuple[float, float, float], float]:
    """Rotate a unit normal from optical frame into gravity-leveled anchor horizontal frame."""
    q = np.asarray(anchor_q, dtype=np.float64)
    r_hp, _ = pelvis_body_to_anchor_horiz_rotation(anchor_base)
    waist = WaistState(
        yaw_rad=float(q[WAIST_YAW_IDX]),
        roll_rad=float(q[WAIST_ROLL_IDX]),
        pitch_rad=float(q[WAIST_PITCH_IDX]),
        source="anchor_q",
    )
    t_ho = _make_T(r_hp, (0.0, 0.0, 0.0)) @ pelvis_to_optical_matrix(waist)
    n_horiz = t_ho[:3, :3] @ np.asarray(normal_optical, dtype=np.float64)
    n_horiz /= np.linalg.norm(n_horiz) + 1e-12
    tilt_from_vertical_deg = math.degrees(math.asin(max(-1.0, min(1.0, float(n_horiz[2])))))
    return (float(n_horiz[0]), float(n_horiz[1]), float(n_horiz[2])), tilt_from_vertical_deg


def read_live_waist_state(
    interface: str = "enP2p1s0",
    timeout_s: float = 3.0,
) -> WaistState:
    """Read live waist joint angles (yaw/roll/pitch) and pelvis IMU from Unitree DDS rt/lowstate."""
    global _DDS_INITIALIZED_IFACE
    try:
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
    except ImportError as exc:
        raise RuntimeError(
            "unitree_sdk2py is not installed in this Python environment. "
            "On G1 Thor, run with /home/jeir/miniconda3/envs/unitree-lerobot/bin/python "
            "(or pass --zero-waist / --waist YAW ROLL PITCH)."
        ) from exc

    if _DDS_INITIALIZED_IFACE is None:
        if interface:
            ChannelFactoryInitialize(0, interface)
        else:
            ChannelFactoryInitialize(0)
        _DDS_INITIALIZED_IFACE = interface

    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(None, 0)
    sample = None
    deadline = time.time() + timeout_s
    try:
        while time.time() < deadline:
            sample = sub.Read(0.1)
            if sample is not None:
                break
    finally:
        sub.Close()

    if sample is None:
        raise TimeoutError(
            f"No rt/lowstate message received on interface '{interface}' within {timeout_s:.1f}s"
        )

    imu_rpy = tuple(float(v) for v in sample.imu_state.rpy)
    return WaistState(
        yaw_rad=float(sample.motor_state[WAIST_YAW_IDX].q),
        roll_rad=float(sample.motor_state[WAIST_ROLL_IDX].q),
        pitch_rad=float(sample.motor_state[WAIST_PITCH_IDX].q),
        imu_rpy_rad=(imu_rpy[0], imu_rpy[1], imu_rpy[2]),
        mode_machine=int(sample.mode_machine),
        timestamp=time.time(),
        source=f"rt/lowstate@{interface}",
    )
