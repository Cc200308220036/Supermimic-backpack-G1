"""Read-only Pinocchio kinematics transforming chest_camera optical 3D points into G1 pelvis frames.

Uses Agent-Harness's G1-BP URDF (read-only) + calibrated `chest_extrinsics.json` + live `rt/lowstate`
waist joints and pelvis IMU quaternion. Outputs both pelvis body coordinates and gravity-leveled
horizontal pelvis coordinates (+X forward, +Y left, +Z vertical up).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from threading import Lock
from typing import Any, Sequence

import numpy as np
import pinocchio as pin

from hpr_bp_g1.config import robot_model_paths
from hpr_bp_g1.motion.joints import BODY_JOINTS, URDF_NAME, WAIST_JOINTS
from hpr_bp_g1.motion.robot import RobotDescription
from hpr_bp_g1.runtime.arm_sdk import LiveState

MAX_POSE_GAP_S = 0.25
RIGHT_MIDDLE_FINGERTIP_IN_WRIST_M = np.array([0.170361, 0.044906, 0.006765], dtype=np.float64)


def quat_wxyz_to_rotation(quaternion_wxyz: Sequence[float]) -> np.ndarray:
    w, x, y, z = (float(v) for v in quaternion_wxyz)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if not 0.95 < n < 1.05:
        raise ValueError(f"骨盆姿态四元数模长异常：{n:.4f}")
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def world_from_level(pelvis_to_world: np.ndarray) -> np.ndarray:
    forward = pelvis_to_world[:2, 0].copy()
    length = float(np.linalg.norm(forward))
    if length < 1e-6:
        raise ValueError("骨盆前向水平投影过小")
    x, y = forward / length
    return np.array([[x, -y, 0.0], [y, x, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def load_chest_extrinsics(extrinsics_path: Path) -> tuple[pin.SE3, dict[str, Any]]:
    raw = json.loads(extrinsics_path.read_text(encoding="utf-8"))
    if "T_torso_from_optical" in raw:
        T = np.asarray(raw["T_torso_from_optical"], dtype=np.float64)
        if T.shape != (4, 4) or not np.isfinite(T).all():
            raise ValueError(f"外参矩阵 T_torso_from_optical 格式无效：{extrinsics_path}")
        R, t = T[:3, :3], T[:3, 3]
        # Re-orthonormalize R cleanly via SVD
        U, _, Vt = np.linalg.svd(R)
        R_clean = U @ Vt
        if np.linalg.det(R_clean) < 0:
            U[:, -1] *= -1
            R_clean = U @ Vt
        return pin.SE3(R_clean, t), raw

    link = raw["torso_to_chest_link"]
    R_link = pin.rpy.rpyToMatrix(*[float(v) for v in link["rpy_rad"]])
    t_link = np.asarray(link["xyz_m"], dtype=np.float64)
    opt_rpy = raw.get("optical_rpy_rad", [-math.pi / 2.0, 0.0, -math.pi / 2.0])
    R_opt = pin.rpy.rpyToMatrix(*[float(v) for v in opt_rpy])
    return pin.SE3(R_link, t_link) * pin.SE3(R_opt, np.zeros(3)), raw


@dataclass(frozen=True)
class ChestPelvisPose:
    pelvis_from_optical: pin.SE3
    torso_from_optical: pin.SE3
    pelvis_to_world: np.ndarray
    level_from_pelvis: np.ndarray
    pelvis_tilt_deg: float
    waist_rad: dict[str, float]
    state_tick: int
    receipt_gap_ms: float
    state_received_at: str
    joint_position_rad: dict[str, float]
    quaternion_wxyz: tuple[float, ...]
    fingertip_in_pelvis_m: tuple[float, float, float]
    fingertip_in_horiz_m: tuple[float, float, float]
    horiz_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def locate(self, optical_position_m: Sequence[float]) -> dict[str, Any]:
        p_opt = np.asarray(optical_position_m, dtype=np.float64)
        p_torso = self.torso_from_optical.act(p_opt)
        p_pelvis_body = self.pelvis_from_optical.act(p_opt)
        p_horiz = (self.level_from_pelvis @ p_pelvis_body) + np.asarray(self.horiz_offset_m, dtype=np.float64)
        return {
            "coordinate_frame": "pelvis",
            "position_m": [round(float(v), 5) for v in p_pelvis_body],
            "pelvis_horiz_m": [round(float(v), 5) for v in p_horiz],
            "torso_position_m": [round(float(v), 5) for v in p_torso],
            "horiz_offset_m": [round(float(v), 5) for v in self.horiz_offset_m],
            "waist_rad": {k: round(float(v), 5) for k, v in self.waist_rad.items()},
            "waist_deg": {k: round(math.degrees(float(v)), 2) for k, v in self.waist_rad.items()},
            "pelvis_tilt_deg": round(float(self.pelvis_tilt_deg), 2),
            "state_tick": self.state_tick,
            "receipt_gap_ms": self.receipt_gap_ms,
        }


class ChestPelvisTracker:
    """Tracks live G1 waist + right-arm FK and transforms chest_camera optical points to pelvis."""

    def __init__(
        self,
        extrinsics_path: Path,
        *,
        horiz_offset_m: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> None:
        self.extrinsics_path = Path(extrinsics_path).resolve()
        self.torso_from_optical, self.extrinsics_meta = load_chest_extrinsics(self.extrinsics_path)
        self.horiz_offset_m = tuple(float(v) for v in horiz_offset_m)

        urdf_path, _ = robot_model_paths("g1-bp")
        robot = RobotDescription.load(urdf_path.with_name("robot.json"))
        self.model = pin.buildModelFromUrdf(str(urdf_path))
        if robot.root_frame != "pelvis" or not self.model.existFrame("torso_link"):
            raise ValueError("G1-BP URDF 缺少 pelvis 或 torso_link")

        self.pelvis_id = self.model.getFrameId(robot.root_frame)
        self.torso_id = self.model.getFrameId("torso_link")
        self.wrist_id = self.model.getFrameId("right_wrist_yaw_link")
        self.data = self.model.createData()
        self.q = pin.neutral(self.model)

        self.joint_indices: dict[int, int] = {}
        for joint in BODY_JOINTS:
            name = URDF_NAME[joint]
            if self.model.existJointName(name):
                mj = self.model.joints[self.model.getJointId(name)]
                if mj.nq == 1:
                    self.joint_indices[joint] = mj.idx_q
        for joint in WAIST_JOINTS:
            if joint not in self.joint_indices:
                raise ValueError(f"机器人模型缺少腰部关节 {URDF_NAME[joint]}")

        self.state = LiveState()
        self.received_at: datetime | None = None
        self.lock = Lock()

    def update(self, message: Any) -> None:
        received_at = datetime.now(timezone.utc)
        with self.lock:
            self.state.update(message)
            self.received_at = received_at

    def pose_at(self, rgb_received_at: str | None = None) -> ChestPelvisPose:
        now_time = datetime.now(timezone.utc) if rgb_received_at is None else datetime.fromisoformat(rgb_received_at)
        with self.lock:
            sample = self.state.read()
            received_at = self.received_at
        if received_at is None:
            raise TimeoutError("尚未收到 rt/lowstate 反馈")
        gap_s = abs((now_time - received_at).total_seconds())
        if gap_s > MAX_POSE_GAP_S:
            raise TimeoutError(f"彩色图与关节状态接收时间相差 {gap_s * 1000:.1f} ms")

        joint_position = {URDF_NAME[j]: float(sample.motor_state[j].q) for j in BODY_JOINTS}
        quaternion = tuple(float(v) for v in sample.imu_state.quaternion)
        if not all(np.isfinite(v) for v in joint_position.values()):
            raise ValueError("关节角含有无效数值")

        pelvis_to_world = quat_wxyz_to_rotation(quaternion)
        level_from_pelvis = world_from_level(pelvis_to_world).T @ pelvis_to_world
        cos_tilt = max(-1.0, min(1.0, float(pelvis_to_world[2, 2])))
        pelvis_tilt_deg = math.degrees(math.acos(cos_tilt))

        self.q[:] = pin.neutral(self.model)
        waist_rad: dict[str, float] = {}
        for j, idx_q in self.joint_indices.items():
            name = URDF_NAME[j]
            self.q[idx_q] = joint_position[name]
            if j in WAIST_JOINTS:
                waist_rad[name] = joint_position[name]

        pin.framesForwardKinematics(self.model, self.data, self.q)
        pelvis_from_torso = self.data.oMf[self.pelvis_id].actInv(self.data.oMf[self.torso_id])
        pelvis_from_optical = pelvis_from_torso * self.torso_from_optical

        pelvis_from_wrist = self.data.oMf[self.pelvis_id].actInv(self.data.oMf[self.wrist_id])
        tip_pelvis = pelvis_from_wrist.act(RIGHT_MIDDLE_FINGERTIP_IN_WRIST_M)
        tip_horiz = level_from_pelvis @ tip_pelvis

        return ChestPelvisPose(
            pelvis_from_optical=pelvis_from_optical,
            torso_from_optical=self.torso_from_optical,
            pelvis_to_world=pelvis_to_world,
            level_from_pelvis=level_from_pelvis,
            pelvis_tilt_deg=pelvis_tilt_deg,
            waist_rad=waist_rad,
            state_tick=int(sample.tick),
            receipt_gap_ms=round(gap_s * 1000.0, 3),
            state_received_at=received_at.isoformat(),
            joint_position_rad=joint_position,
            quaternion_wxyz=quaternion,
            fingertip_in_pelvis_m=tuple(float(v) for v in tip_pelvis),
            fingertip_in_horiz_m=tuple(float(v) for v in tip_horiz),
            horiz_offset_m=self.horiz_offset_m,
        )
