"""Pure NumPy + ONNX Runtime inference engine for SuperMimic on Unitree G1 (29-DoF).

Zero MuJoCo / PyTorch / SciPy runtime dependencies so it runs cleanly on G1 onboard PC2 (Jetson Orin)
or any Ubuntu/macOS host with only `numpy` and `onnxruntime`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import onnxruntime as ort

# Canonical Unitree G1 29-DoF motor ordering in `unitree_sdk2` (unitree_hg LowState/LowCmd indices 0..28).
G1_29DOF_SDK_JOINTS: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def quat_wxyz_to_mat(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert quaternion [w, x, y, z] to 3x3 rotation matrix (body -> world), matching MuJoCo mju_quat2Mat."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / norm
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def yaw_only_mat(rot_mat: np.ndarray) -> np.ndarray:
    """Extract pure Z-axis yaw rotation matrix from a 3x3 rotation matrix."""
    yaw = float(np.arctan2(rot_mat[1, 0], rot_mat[0, 0]))
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def verify_bundle_files(bundle_dir: Path) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Load deploy_config.json and verify manifest.json SHA-256 checksums if present."""
    config_path = bundle_dir / "deploy_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing deploy_config.json in {bundle_dir}")
    config = json.loads(config_path.read_text(encoding="utf-8"))

    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.is_file():
        return config, None

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, record in manifest.get("files", {}).items():
        path = (bundle_dir / name).resolve(strict=True)
        if not path.is_relative_to(bundle_dir.resolve()):
            raise ValueError(f"Manifest entry escapes bundle root: {name}")
        if path.stat().st_size != record["bytes"] or sha256_file(path) != record["sha256"]:
            raise ValueError(f"Checksum mismatch for bundle file: {name}")
    return config, manifest


@dataclass(frozen=True)
class MotionClip:
    clip_id: str
    path: Path
    joint_pos: np.ndarray        # (T, 29) float32 in policy joint order
    joint_vel: np.ndarray        # (T, 29) float32 in policy joint order
    joints_cat: np.ndarray       # (T, 58) float32 [joint_pos, joint_vel]
    root_rotations: np.ndarray   # (T, 3, 3) float64
    fps: float

    @property
    def num_frames(self) -> int:
        return int(self.joint_pos.shape[0])


def load_motion_clip(npz_path: Path, clip_id: str | None = None) -> MotionClip:
    with np.load(npz_path, allow_pickle=False) as data:
        joint_pos = np.asarray(data["joint_pos"], dtype=np.float32)
        joint_vel = np.asarray(data["joint_vel"], dtype=np.float32)
        root_quat_w = np.asarray(data["root_quat_w"], dtype=np.float64)
        fps = float(np.asarray(data["fps"]).reshape(-1)[0]) if "fps" in data else 50.0

    if joint_pos.ndim != 2 or joint_pos.shape[1] != 29:
        raise ValueError(f"Expected joint_pos shape (T, 29), got {joint_pos.shape} in {npz_path}")
    if joint_vel.shape != joint_pos.shape:
        raise ValueError(f"Expected joint_vel shape {joint_pos.shape}, got {joint_vel.shape}")
    if root_quat_w.shape != (joint_pos.shape[0], 4):
        raise ValueError(f"Expected root_quat_w shape (T, 4), got {root_quat_w.shape}")
    if not (np.isfinite(joint_pos).all() and np.isfinite(joint_vel).all() and np.isfinite(root_quat_w).all()):
        raise ValueError(f"Non-finite values in motion file {npz_path}")

    root_rotations = np.array([quat_wxyz_to_mat(q) for q in root_quat_w], dtype=np.float64)
    joints_cat = np.concatenate([joint_pos, joint_vel], axis=1).astype(np.float32)
    return MotionClip(
        clip_id=clip_id or npz_path.stem,
        path=npz_path,
        joint_pos=joint_pos,
        joint_vel=joint_vel,
        joints_cat=joints_cat,
        root_rotations=root_rotations,
        fps=fps,
    )


@dataclass
class StepOutput:
    frame: int
    clip_finished: bool
    action_policy: np.ndarray      # (29,) raw network output in policy order
    target_q_sdk: np.ndarray       # (29,) clipped target joint pos in Unitree SDK2 order
    inference_ms: float
    tilt_deg: float
    proj_gravity: np.ndarray       # (3,)


class SuperMimicPolicyEngine:
    """Stateful 10-frame history SuperMimic ONNX policy engine for Unitree G1 29-DoF."""

    def __init__(
        self,
        bundle_dir: Path,
        *,
        onnx_path: Path | None = None,
        verify_manifest: bool = True,
        intra_threads: int = 1,
        use_yaw_align: bool = True,
        end_mode: str = "hold_last",
    ) -> None:
        self.bundle_dir = bundle_dir.resolve()
        if verify_manifest:
            self.config, self.manifest = verify_bundle_files(self.bundle_dir)
        else:
            self.config = json.loads((self.bundle_dir / "deploy_config.json").read_text(encoding="utf-8"))
            self.manifest = None

        self.layout = self.config["layout"]
        self.policy_dt = float(self.layout["policy_dt_s"])
        self.history_length = int(self.layout["history_length"])
        self.sensor_dim = int(self.layout["sensor_dim"])
        self.goal_dim = int(self.layout["actor_goal_dim"])
        self.goal_ref_frames = int(self.layout["goal_reference_frames"])
        self.goal_ref_stride = int(self.layout["goal_reference_stride"])
        self.goal_offsets = np.arange(self.goal_ref_frames, dtype=np.int64) * self.goal_ref_stride

        self.use_yaw_align = use_yaw_align
        if end_mode not in ("hold_last", "loop", "stop"):
            raise ValueError(f"Unsupported end_mode={end_mode!r}; expected hold_last | loop | stop")
        self.end_mode = end_mode

        # Build explicit joint index mapping between Unitree SDK2 (0..28) and policy order.
        self.policy_joint_names = tuple(self.layout["joint_names"])
        if len(self.policy_joint_names) != 29 or set(self.policy_joint_names) != set(G1_29DOF_SDK_JOINTS):
            raise ValueError("Policy joint_names do not match the 29-DoF Unitree G1 joint set")
        sdk_name_to_idx = {name: i for i, name in enumerate(G1_29DOF_SDK_JOINTS)}
        policy_name_to_idx = {name: i for i, name in enumerate(self.policy_joint_names)}
        self.sdk_to_policy = np.array([sdk_name_to_idx[n] for n in self.policy_joint_names], dtype=np.int64)
        self.policy_to_sdk = np.array([policy_name_to_idx[n] for n in G1_29DOF_SDK_JOINTS], dtype=np.int64)

        # Policy-order parameters.
        self.default_q_policy = np.asarray(self.config["default_joint_position_rad"], dtype=np.float32)
        self.default_dq_policy = np.asarray(self.config["default_joint_velocity_rad_s"], dtype=np.float32)
        self.action_offset_policy = np.asarray(self.layout["action_offset"], dtype=np.float32)
        self.action_scale_policy = np.asarray(self.layout["action_scale"], dtype=np.float32)

        # Control PD gains & limits stored in SDK order for direct LowCmd dispatch.
        joint_rows = self.config["control"]["joints"]
        kp_policy = np.array([row["kp_nm_per_rad"] for row in joint_rows], dtype=np.float32)
        kd_policy = np.array([row["kd_nm_s_per_rad"] for row in joint_rows], dtype=np.float32)
        limits_policy = np.array([row["joint_limit_rad"] for row in joint_rows], dtype=np.float32)
        soft_limits_policy = np.array([row["soft_joint_limit_rad"] for row in joint_rows], dtype=np.float32)

        self.kp_sdk = kp_policy[self.policy_to_sdk]
        self.kd_sdk = kd_policy[self.policy_to_sdk]
        self.default_q_sdk = self.default_q_policy[self.policy_to_sdk]
        self.joint_limits_sdk = limits_policy[self.policy_to_sdk]
        self.soft_limits_sdk = soft_limits_policy[self.policy_to_sdk]

        # Load ONNX Runtime session.
        model_file = (onnx_path or (self.bundle_dir / "policy_motion.onnx")).resolve()
        if not model_file.is_file():
            raise FileNotFoundError(f"ONNX policy not found: {model_file}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = intra_threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_file),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._validate_onnx_io()

        # Runtime state.
        self.clip: MotionClip | None = None
        self.history = np.zeros((self.history_length, self.sensor_dim), dtype=np.float32)
        self.prev_action = np.zeros(29, dtype=np.float32)
        self.yaw_align = np.eye(3, dtype=np.float64)
        self.frame = 0
        self._first_step_pending = False

    def _validate_onnx_io(self) -> None:
        inputs = {i.name: i.shape for i in self.session.get_inputs()}
        outputs = {o.name: o.shape for o in self.session.get_outputs()}
        expected_in = {"history": [1, self.history_length, self.sensor_dim], "goal": [1, self.goal_dim]}
        expected_out = {"actions": [1, 29]}
        if inputs != expected_in:
            raise ValueError(f"ONNX inputs mismatch: got {inputs}, expected {expected_in}")
        if outputs != expected_out:
            raise ValueError(f"ONNX outputs mismatch: got {outputs}, expected {expected_out}")

    def list_bundle_motions(self) -> list[dict[str, Any]]:
        return list(self.config.get("motions", []))

    def load_clip(self, clip_selector: str | Path) -> MotionClip:
        """Load a clip by file path or by clip_id from deploy_config.json."""
        p = Path(clip_selector)
        if p.is_file():
            self.clip = load_motion_clip(p)
            return self.clip
        for entry in self.config.get("motions", []):
            if entry["clip_id"] == str(clip_selector):
                self.clip = load_motion_clip(self.bundle_dir / entry["file"], clip_id=entry["clip_id"])
                return self.clip
        raise FileNotFoundError(
            f"Motion clip {clip_selector!r} not found as file or bundle clip_id "
            f"(available count={len(self.config.get('motions', []))})"
        )

    def clip_init_pose_sdk(self, frame: int = 0) -> np.ndarray:
        """Return reference joint pose at `frame` in SDK order, clipped to soft limits."""
        if self.clip is None:
            raise RuntimeError("No motion clip loaded")
        q_pol = self.clip.joint_pos[min(frame, self.clip.num_frames - 1)]
        q_sdk = q_pol[self.policy_to_sdk]
        return np.clip(q_sdk, self.soft_limits_sdk[:, 0], self.soft_limits_sdk[:, 1]).astype(np.float32)

    def build_sensor(
        self,
        q_sdk: np.ndarray,
        dq_sdk: np.ndarray,
        base_rotation: np.ndarray,
        gyro_pelvis: np.ndarray,
        prev_action: np.ndarray,
        *,
        encoder_bias_policy: np.ndarray | None = None,
    ) -> np.ndarray:
        """Construct single-frame 93-dim proprioceptive observation in policy order."""
        q_pol = np.asarray(q_sdk, dtype=np.float32)[self.sdk_to_policy]
        dq_pol = np.asarray(dq_sdk, dtype=np.float32)[self.sdk_to_policy]
        if encoder_bias_policy is not None:
            q_pol = q_pol + np.asarray(encoder_bias_policy, dtype=np.float32)
        proj_gravity = (-base_rotation[2]).astype(np.float32)
        gyro = np.asarray(gyro_pelvis, dtype=np.float32)
        return np.concatenate(
            [
                proj_gravity,
                gyro,
                q_pol - self.default_q_policy,
                dq_pol - self.default_dq_policy,
                np.asarray(prev_action, dtype=np.float32),
            ]
        ).astype(np.float32)

    def build_goal(self, frame: int, aligned_rotation: np.ndarray) -> np.ndarray:
        """Construct 640-dim future motion goal from 10 strided reference frames."""
        if self.clip is None:
            raise RuntimeError("No motion clip loaded")
        indices = np.minimum(frame + self.goal_offsets, self.clip.num_frames - 1)
        relative = (aligned_rotation.T @ self.clip.root_rotations[indices])[..., :2]
        return np.concatenate([self.clip.joints_cat[indices].ravel(), relative.ravel()]).astype(np.float32)

    def reset(
        self,
        q_sdk: np.ndarray,
        dq_sdk: np.ndarray,
        quat_wxyz: np.ndarray,
        gyro_pelvis: np.ndarray,
        *,
        start_frame: int = 0,
    ) -> None:
        """Latch initial yaw alignment and initialize the 10-frame history buffer with repeated frame 0."""
        if self.clip is None:
            raise RuntimeError("Call load_clip() before reset()")
        self.frame = int(np.clip(start_frame, 0, self.clip.num_frames - 1))
        r_imu = quat_wxyz_to_mat(quat_wxyz)
        if self.use_yaw_align:
            self.yaw_align = yaw_only_mat(self.clip.root_rotations[self.frame]) @ yaw_only_mat(r_imu).T
        else:
            self.yaw_align = np.eye(3, dtype=np.float64)
        r_aligned = self.yaw_align @ r_imu

        self.prev_action = np.zeros(29, dtype=np.float32)
        first_sensor = self.build_sensor(q_sdk, dq_sdk, r_aligned, gyro_pelvis, self.prev_action)
        # Match training/run_motion.py reset contract: repeat first physical sample across all 10 slots.
        self.history = np.repeat(first_sensor[None, :], self.history_length, axis=0)
        self._first_step_pending = True

    def step(
        self,
        q_sdk: np.ndarray,
        dq_sdk: np.ndarray,
        quat_wxyz: np.ndarray,
        gyro_pelvis: np.ndarray,
        *,
        clip_to_limits: bool = True,
    ) -> StepOutput:
        """Run one 50 Hz policy step: update 10-frame history, infer ONNX, return SDK joint targets."""
        if self.clip is None:
            raise RuntimeError("No motion clip loaded")

        r_imu = quat_wxyz_to_mat(quat_wxyz)
        r_aligned = self.yaw_align @ r_imu
        proj_g = (-r_aligned[2]).astype(np.float32)
        cos_tilt = float(np.clip(r_imu[2, 2], -1.0, 1.0))
        tilt_deg = float(np.degrees(np.arccos(cos_tilt)))

        if self._first_step_pending:
            # Frame 0 already filled history in reset(); keep exact causal alignment with run_motion.py.
            self._first_step_pending = False
        else:
            sensor = self.build_sensor(q_sdk, dq_sdk, r_aligned, gyro_pelvis, self.prev_action)
            self.history[:-1] = self.history[1:]
            self.history[-1] = sensor

        cur_frame = self.frame
        goal = self.build_goal(cur_frame, r_aligned)

        t0 = perf_counter()
        action_pol = self.session.run(
            ["actions"],
            {"history": self.history[None, :, :], "goal": goal[None, :]},
        )[0][0]
        inference_ms = (perf_counter() - t0) * 1e3

        if not np.isfinite(action_pol).all():
            raise ValueError(f"ONNX policy produced non-finite action at frame {cur_frame}")

        self.prev_action = action_pol.astype(np.float32, copy=True)

        target_q_pol = self.action_offset_policy + self.action_scale_policy * action_pol
        target_q_sdk = target_q_pol[self.policy_to_sdk].astype(np.float32)
        if clip_to_limits:
            target_q_sdk = np.clip(target_q_sdk, self.joint_limits_sdk[:, 0], self.joint_limits_sdk[:, 1])

        clip_finished = False
        if cur_frame + 1 >= self.clip.num_frames:
            if self.end_mode == "loop":
                self.frame = 0
            elif self.end_mode == "hold_last":
                self.frame = self.clip.num_frames - 1
            else:
                clip_finished = True
        else:
            self.frame = cur_frame + 1

        return StepOutput(
            frame=cur_frame,
            clip_finished=clip_finished,
            action_policy=action_pol.astype(np.float32),
            target_q_sdk=target_q_sdk,
            inference_ms=inference_ms,
            tilt_deg=tilt_deg,
            proj_gravity=proj_g,
        )
