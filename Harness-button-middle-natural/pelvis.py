"""使用 Agent-Harness 的机器人模型与只读关节状态，把头部光学点转换到骨盆系。"""

from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Lock

import numpy as np
import pinocchio as pin

from hpr_bp_g1.config import robot_model_paths
from hpr_bp_g1.motion.joints import BODY_JOINTS, URDF_NAME, WAIST_JOINTS
from hpr_bp_g1.motion.robot import RobotDescription
from hpr_bp_g1.runtime.arm_sdk import LiveState


MAX_POSE_GAP_S = 0.1


@dataclass(frozen=True)
class PelvisPose:
    pelvis_from_optical: pin.SE3
    waist_rad: dict[str, float]
    state_tick: int
    receipt_gap_ms: float
    state_received_at: str
    joint_position_rad: dict[str, float]
    quaternion_wxyz: tuple[float, ...]

    def locate(self, optical_position_m):
        point = self.pelvis_from_optical.act(np.asarray(optical_position_m, dtype=float))
        return {
            "coordinate_frame": "pelvis",
            "position_m": point.tolist(),
            "waist_rad": self.waist_rad,
            "state_tick": self.state_tick,
            "receipt_gap_ms": self.receipt_gap_ms,
        }


class PelvisTracker:
    def __init__(self) -> None:
        urdf_path, _ = robot_model_paths("g1-bp")
        robot = RobotDescription.load(urdf_path.with_name("robot.json"))
        head = robot.camera("head")
        self.model = pin.buildModelFromUrdf(str(urdf_path))
        if robot.root_frame != "pelvis" or not all(
            self.model.existFrame(name) for name in (robot.root_frame, head.frame)
        ):
            raise ValueError("机器人模型缺少骨盆或头部相机坐标系")

        self.pelvis_id = self.model.getFrameId(robot.root_frame)
        self.head_id = self.model.getFrameId(head.frame)
        self.head_from_optical = pin.SE3(
            pin.rpy.rpyToMatrix(*head.optical_rpy_rad), np.zeros(3)
        )
        self.data = self.model.createData()
        self.q = pin.neutral(self.model)
        self.waist_indices = {}
        for joint in WAIST_JOINTS:
            name = URDF_NAME[joint]
            if not self.model.existJointName(name):
                raise ValueError(f"机器人模型缺少腰部关节 {name}")
            model_joint = self.model.joints[self.model.getJointId(name)]
            if model_joint.nq != 1:
                raise ValueError(f"腰部关节 {name} 需要一个角度值")
            self.waist_indices[joint] = model_joint.idx_q

        self.state = LiveState()
        self.received_at: datetime | None = None
        self.lock = Lock()

    def update(self, message) -> None:
        received_at = datetime.now(timezone.utc)
        with self.lock:
            self.state.update(message)
            self.received_at = received_at

    def pose_at(self, rgb_received_at: str) -> PelvisPose:
        image_time = datetime.fromisoformat(rgb_received_at)
        with self.lock:
            sample = self.state.read()
            received_at = self.received_at
        if received_at is None:
            raise TimeoutError("缺少腰部状态接收时间")
        gap_s = abs((image_time - received_at).total_seconds())
        if gap_s > MAX_POSE_GAP_S:
            raise TimeoutError(f"彩色图与腰部状态接收时间相差 {gap_s * 1000:.1f} ms")

        joint_position = {
            URDF_NAME[joint]: float(sample.motor_state[joint].q) for joint in BODY_JOINTS
        }
        quaternion = tuple(map(float, sample.imu_state.quaternion))
        if not all(np.isfinite(value) for value in joint_position.values()):
            raise ValueError("关节角含有无效数值")
        if len(quaternion) != 4 or not 0.95 < np.linalg.norm(quaternion) < 1.05:
            raise ValueError("骨盆姿态四元数无效")

        waist_rad = {}
        for joint, idx_q in self.waist_indices.items():
            name = URDF_NAME[joint]
            self.q[idx_q] = waist_rad[name] = joint_position[name]

        pin.framesForwardKinematics(self.model, self.data, self.q)
        pelvis_from_head = self.data.oMf[self.pelvis_id].actInv(self.data.oMf[self.head_id])
        return PelvisPose(
            pelvis_from_optical=pelvis_from_head * self.head_from_optical,
            waist_rad=waist_rad,
            state_tick=int(sample.tick),
            receipt_gap_ms=round(gap_s * 1000, 3),
            state_received_at=received_at.isoformat(),
            joint_position_rad=joint_position,
            quaternion_wxyz=quaternion,
        )
