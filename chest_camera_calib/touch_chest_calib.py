#!/usr/bin/env python3
"""Scheme A: Whiteboard-dot + G1 Right-Middle-Fingertip Touch Calibration for chest_camera.

Strictly READ-ONLY on robot state (rt/lowstate) and PC2 camera ZMQ (chest_camera).
Never publishes any motor command or alters robot control mode.

Workflow (via zero-lag browser UI at http://<thor-ip>:8099):
  1. Stick 6+ visible dots/stickers on the whiteboard in the high-button zone (and verify FOV in live view).
  2. Click "Freeze Snapshot" (arms down, pelvis still) to lock RGB + Depth + waist pose q_photo.
  3. Click each dot center on the frozen photo (#1, #2, ...); depth is checked immediately on click.
  4. Touch each highlighted dot in order with G1's right middle fingertip (gently, don't bend rubber finger)
     and press Space / click "Record Touch" (or press Enter in terminal). Waist motion during touches is
     automatically compensated via pelvis FK!
  5. (Recommended) Move whiteboard ~10 cm closer/farther, click "New Group (Unfreeze)", add 3-4 more points.
  6. Click "Solve Extrinsics" to compute T_{torso_link <- chest_optical}, run LOOCV, and save chest_extrinsics.json.

Run on Thor:
  ~/src/agent-harness/.pixi/envs/backpack/bin/python touch_chest_calib.py
  ~/src/agent-harness/.pixi/envs/backpack/bin/python touch_chest_calib.py --self-test
  ~/src/agent-harness/.pixi/envs/backpack/bin/python touch_chest_calib.py --solve sessions/touch-calib-...
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import socket
import sys
from threading import Event, Lock, Thread
import time
from typing import Any

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import zmq

HARNESS_ROOT = Path.home() / "src" / "agent-harness"
for _mod in ("hpr-bp-g1", "hpr-bp-g1-bridge"):
    _p = str(HARNESS_ROOT / "modules" / _mod / "src")
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Verified exact match (1.3e-6 m) between Pinocchio URDF and MuJoCo rubber-hand g1_kinematics.xml:
# site "right_middle_fingertip" expressed in body "right_wrist_yaw_link" (meters)
RIGHT_MIDDLE_FINGERTIP_IN_WRIST_M = np.array([0.170361, 0.044906, 0.006765], dtype=np.float64)

OPTICAL_RPY_RAD = (-math.pi / 2.0, 0.0, -math.pi / 2.0)
R_LINK_FROM_OPTICAL = np.array(
    [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
    dtype=np.float64,
)


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def inv_T(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def pack_se3(T: np.ndarray) -> np.ndarray:
    return np.concatenate([Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]])


def unpack_se3(vec6: np.ndarray) -> np.ndarray:
    return make_T(Rotation.from_rotvec(vec6[:3]).as_matrix(), vec6[3:6])


def rot_to_rpy_xyz(R: np.ndarray) -> tuple[float, float, float]:
    rpy = Rotation.from_matrix(R).as_euler("xyz", degrees=False)
    return (float(rpy[0]), float(rpy[1]), float(rpy[2]))


def kabsch_se3(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Solve rigid transform T such that T @ src_i ≈ dst_i (returns 4x4 T_{dst <- src})."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    c_src = src.mean(axis=0)
    c_dst = dst.mean(axis=0)
    H = (src - c_src).T @ (dst - c_dst)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = c_dst - R @ c_src
    return make_T(R, t)


def project_points(pts_torso: np.ndarray, T_cam_from_torso: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    pts_cam = (T_cam_from_torso[:3, :3] @ pts_torso.T).T + T_cam_from_torso[:3, 3]
    proj, _ = cv2.projectPoints(
        pts_cam.reshape(-1, 1, 3),
        np.zeros((3, 1), dtype=np.float64),
        np.zeros((3, 1), dtype=np.float64),
        K,
        dist,
    )
    return proj.reshape(-1, 2)


def solve_touch_points_core(
    pts_torso: np.ndarray,
    uvs: np.ndarray,
    pts_opt_depth: list[np.ndarray | None],
    K: np.ndarray,
    dist: np.ndarray,
    *,
    depth_weight_px_per_m: float = 0.0,
) -> dict[str, Any]:
    """Solve T_{torso_link <- chest_optical} from matched (p_torso, uv, optional p_opt_depth) points."""
    pts_torso = np.asarray(pts_torso, dtype=np.float64)
    uvs = np.asarray(uvs, dtype=np.float64)
    n = len(pts_torso)
    if n < 4:
        raise ValueError(f"至少需要 4 个标定点（建议 6-10 个），当前仅 {n} 个")

    # Check 3D spread / coplanarity
    centered = pts_torso - pts_torso.mean(axis=0)
    _, svals, _ = np.linalg.svd(centered, full_matrices=False)
    min_spread_mm = float(svals[-1] * 1000.0 / math.sqrt(max(n, 1)))
    nearly_coplanar = min_spread_mm < 15.0

    # Collect candidate initializations for T_{cam <- torso}
    candidates: list[tuple[str, np.ndarray]] = []

    # 1) Kabsch 3D-3D SVD using valid depth points
    valid_d_idx = [i for i, p in enumerate(pts_opt_depth) if p is not None and np.isfinite(p).all() and p[2] > 0.05]
    if len(valid_d_idx) >= 3:
        src_opt = np.array([pts_opt_depth[i] for i in valid_d_idx], dtype=np.float64)
        dst_torso = pts_torso[valid_d_idx]
        T_tc_kabsch = kabsch_se3(src_opt, dst_torso)
        candidates.append(("KABSCH_3D", inv_T(T_tc_kabsch)))

    # 2) OpenCV solvePnP candidates (handles both planar and 3D configurations)
    pnp_flags = [("SQPNP", cv2.SOLVEPNP_SQPNP), ("EPNP", cv2.SOLVEPNP_EPNP), ("ITERATIVE", cv2.SOLVEPNP_ITERATIVE)]
    if n == 4:
        pnp_flags.append(("IPPE", cv2.SOLVEPNP_IPPE))
    for name, flag in pnp_flags:
        try:
            ok, rvec, tvec = cv2.solvePnP(pts_torso, uvs, K, dist, flags=flag)
            if ok and np.isfinite(rvec).all() and np.isfinite(tvec).all():
                R_ct, _ = cv2.Rodrigues(rvec)
                T_ct = make_T(R_ct, tvec)
                # Ensure all points are in front of the camera (Z > 0)
                pts_cam = (R_ct @ pts_torso.T).T + tvec.ravel()
                if np.all(pts_cam[:, 2] > 0.05):
                    candidates.append((name, T_ct))
        except cv2.error:
            continue

    if not candidates:
        raise RuntimeError("无法找到有效的初始相机位姿，请检查标定点坐标与像素是否一一对应。")

    def reproj_rms(T_ct: np.ndarray) -> float:
        proj = project_points(pts_torso, T_ct, K, dist)
        errs = np.linalg.norm(proj - uvs, axis=1)
        return float(np.sqrt(np.mean(errs ** 2)))

    # Rank candidates by combined 2D reproj + 3D consistency (avoids planar mirror ambiguity)
    def score_candidate(T_ct: np.ndarray) -> float:
        rms2d = reproj_rms(T_ct)
        if len(valid_d_idx) >= 3:
            pts_cam = (T_ct[:3, :3] @ pts_torso[valid_d_idx].T).T + T_ct[:3, 3]
            src_opt = np.array([pts_opt_depth[i] for i in valid_d_idx], dtype=np.float64)
            err3d_mm = float(np.mean(np.linalg.norm(pts_cam - src_opt, axis=1)) * 1000.0)
            return rms2d + 0.1 * err3d_mm
        return rms2d

    candidates.sort(key=lambda item: score_candidate(item[1]))
    best_name, T_ct_init = candidates[0]

    # Nonlinear refinement: pure 2D reprojection (plus tiny optional depth term if requested)
    def residual_fn(vec6: np.ndarray) -> np.ndarray:
        T_ct = unpack_se3(vec6)
        proj = project_points(pts_torso, T_ct, K, dist)
        res_list = [(proj - uvs).ravel()]
        if depth_weight_px_per_m > 0.0 and valid_d_idx:
            pts_cam = (T_ct[:3, :3] @ pts_torso[valid_d_idx].T).T + T_ct[:3, 3]
            z_obs = np.array([pts_opt_depth[i][2] for i in valid_d_idx], dtype=np.float64)
            res_list.append((pts_cam[:, 2] - z_obs) * depth_weight_px_per_m)
        return np.concatenate(res_list)

    opt = least_squares(residual_fn, pack_se3(T_ct_init), loss="soft_l1", f_scale=2.0, max_nfev=2000)
    T_ct_opt = unpack_se3(opt.x)
    T_tc_opt = inv_T(T_ct_opt)

    # Metrics
    proj = project_points(pts_torso, T_ct_opt, K, dist)
    err_px = np.linalg.norm(proj - uvs, axis=1)
    pts_cam_fk = (T_ct_opt[:3, :3] @ pts_torso.T).T + T_ct_opt[:3, 3]

    per_point = []
    err3d_list_mm = []
    depth_diff_mm = []
    for i in range(n):
        p_d = pts_opt_depth[i]
        d_err_mm = None
        z_diff_mm = None
        if p_d is not None and np.isfinite(p_d).all() and p_d[2] > 0.05:
            p_torso_vis = (T_tc_opt[:3, :3] @ p_d) + T_tc_opt[:3, 3]
            d_err_mm = float(np.linalg.norm(p_torso_vis - pts_torso[i]) * 1000.0)
            z_diff_mm = float((p_d[2] - pts_cam_fk[i, 2]) * 1000.0)
            err3d_list_mm.append(d_err_mm)
            depth_diff_mm.append(z_diff_mm)
        per_point.append({
            "index": i + 1,
            "reproj_err_px": round(float(err_px[i]), 2),
            "fk_z_m": round(float(pts_cam_fk[i, 2]), 4),
            "depth_z_m": None if p_d is None else round(float(p_d[2]), 4),
            "err_3d_mm": None if d_err_mm is None else round(d_err_mm, 2),
            "depth_minus_fk_z_mm": None if z_diff_mm is None else round(z_diff_mm, 2),
        })

    # LOOCV (when n >= 6)
    loocv_px_list: list[float] = []
    loocv_3d_list: list[float] = []
    if n >= 6:
        p_full = pack_se3(T_ct_opt)
        for leave in range(n):
            tr = [k for k in range(n) if k != leave]

            def res_l(vec6: np.ndarray) -> np.ndarray:
                T_l = unpack_se3(vec6)
                pr = project_points(pts_torso[tr], T_l, K, dist)
                rl = [(pr - uvs[tr]).ravel()]
                if depth_weight_px_per_m > 0.0:
                    tr_d = [k for k in tr if pts_opt_depth[k] is not None and pts_opt_depth[k][2] > 0.05]
                    if tr_d:
                        pc = (T_l[:3, :3] @ pts_torso[tr_d].T).T + T_l[:3, 3]
                        zo = np.array([pts_opt_depth[k][2] for k in tr_d], dtype=np.float64)
                        rl.append((pc[:, 2] - zo) * depth_weight_px_per_m)
                return np.concatenate(rl)

            opt_l = least_squares(res_l, p_full, loss="soft_l1", f_scale=2.0, max_nfev=400)
            T_ct_l = unpack_se3(opt_l.x)
            pr_l = project_points(pts_torso[leave : leave + 1], T_ct_l, K, dist)[0]
            loocv_px_list.append(float(np.linalg.norm(pr_l - uvs[leave])))
            p_d = pts_opt_depth[leave]
            if p_d is not None and np.isfinite(p_d).all() and p_d[2] > 0.05:
                T_tc_l = inv_T(T_ct_l)
                p_vis_l = (T_tc_l[:3, :3] @ p_d) + T_tc_l[:3, 3]
                loocv_3d_list.append(float(np.linalg.norm(p_vis_l - pts_torso[leave]) * 1000.0))

    T_torso_from_link = make_T(T_tc_opt[:3, :3] @ R_LINK_FROM_OPTICAL.T, T_tc_opt[:3, 3])
    link_xyz = T_torso_from_link[:3, 3].tolist()
    link_rpy_rad = list(rot_to_rpy_xyz(T_torso_from_link[:3, :3]))
    link_rpy_deg = [math.degrees(v) for v in link_rpy_rad]

    return {
        "T_torso_from_optical": T_tc_opt,
        "torso_to_chest_link": {
            "xyz_m": [round(v, 6) for v in link_xyz],
            "rpy_rad": [round(v, 6) for v in link_rpy_rad],
            "rpy_deg": [round(v, 3) for v in link_rpy_deg],
        },
        "metrics": {
            "init_method": best_name,
            "num_points": n,
            "nearly_coplanar": nearly_coplanar,
            "min_3d_spread_mm": round(min_spread_mm, 1),
            "reproj_rms_px": round(float(np.sqrt(np.mean(err_px ** 2))), 2),
            "reproj_max_px": round(float(np.max(err_px)), 2),
            "train_3d_mean_mm": round(float(np.mean(err3d_list_mm)), 2) if err3d_list_mm else None,
            "train_3d_max_mm": round(float(np.max(err3d_list_mm)), 2) if err3d_list_mm else None,
            "depth_minus_fk_z_mean_mm": round(float(np.mean(depth_diff_mm)), 2) if depth_diff_mm else None,
            "depth_minus_fk_z_std_mm": round(float(np.std(depth_diff_mm)), 2) if depth_diff_mm else None,
            "loocv_reproj_mean_px": round(float(np.mean(loocv_px_list)), 2) if loocv_px_list else None,
            "loocv_3d_mean_mm": round(float(np.mean(loocv_3d_list)), 2) if loocv_3d_list else None,
            "loocv_3d_max_mm": round(float(np.max(loocv_3d_list)), 2) if loocv_3d_list else None,
        },
        "per_point": per_point,
    }


class G1FingertipFK:
    """Computes right_middle_fingertip position in photo-time torso_link frame, compensating waist motion."""

    def __init__(self, tip_offset_in_wrist_m: np.ndarray = RIGHT_MIDDLE_FINGERTIP_IN_WRIST_M) -> None:
        import pinocchio as pin
        from hpr_bp_g1.config import robot_model_paths
        from hpr_bp_g1.motion.joints import BODY_JOINTS, URDF_NAME

        self.pin = pin
        urdf_path, _ = robot_model_paths("g1-bp")
        self.model = pin.buildModelFromUrdf(str(urdf_path))
        self.data = self.model.createData()
        self.pelvis_id = self.model.getFrameId("pelvis")
        self.torso_id = self.model.getFrameId("torso_link")
        self.wrist_id = self.model.getFrameId("right_wrist_yaw_link")
        self.tip_offset = np.asarray(tip_offset_in_wrist_m, dtype=np.float64).reshape(3)

        self.joint_idx: dict[int, int] = {}
        for j in BODY_JOINTS:
            name = URDF_NAME[j]
            if self.model.existJointName(name):
                self.joint_idx[j] = self.model.joints[self.model.getJointId(name)].idx_q

    def _fk(self, q29: list[float]) -> tuple[np.ndarray, np.ndarray]:
        q = self.pin.neutral(self.model)
        for j, idx_q in self.joint_idx.items():
            q[idx_q] = float(q29[j])
        self.pin.framesForwardKinematics(self.model, self.data, q)
        T_pt = self.data.oMf[self.pelvis_id].actInv(self.data.oMf[self.torso_id]).homogeneous.copy()
        T_pw = self.data.oMf[self.pelvis_id].actInv(self.data.oMf[self.wrist_id]).homogeneous.copy()
        return T_pt, T_pw

    def fingertip_in_photo_torso(self, q_photo: list[float], q_touch: list[float]) -> dict[str, Any]:
        T_pt_photo, _ = self._fk(q_photo)
        T_pt_touch, T_pw_touch = self._fk(q_touch)
        p_tip_pelvis = (T_pw_touch[:3, :3] @ self.tip_offset) + T_pw_touch[:3, 3]
        T_tp_photo = inv_T(T_pt_photo)
        p_tip_torso_photo = (T_tp_photo[:3, :3] @ p_tip_pelvis) + T_tp_photo[:3, 3]
        # Also compute naive torso-at-touch (for diagnostic display of waist motion)
        T_tw_touch = inv_T(T_pt_touch) @ T_pw_touch
        p_tip_torso_touch = (T_tw_touch[:3, :3] @ self.tip_offset) + T_tw_touch[:3, 3]
        waist_shift_mm = float(np.linalg.norm(p_tip_torso_photo - p_tip_torso_touch) * 1000.0)
        return {
            "p_tip_torso_photo_m": p_tip_torso_photo.tolist(),
            "p_tip_pelvis_m": p_tip_pelvis.tolist(),
            "waist_compensation_mm": round(waist_shift_mm, 2),
        }


def fetch_camera_meta(host: str, meta_port: int, camera_key: str, timeout_ms: int = 3000) -> dict[str, Any]:
    ctx = zmq.Context.instance()
    req = ctx.socket(zmq.REQ)
    req.setsockopt(zmq.LINGER, 0)
    req.setsockopt(zmq.SNDTIMEO, timeout_ms)
    req.setsockopt(zmq.RCVTIMEO, timeout_ms)
    try:
        req.connect(f"tcp://{host}:{meta_port}")
        req.send(b"GET_DATA")
        raw = req.recv_json()
    finally:
        req.close()
    cam = raw.get(camera_key)
    if not isinstance(cam, dict) or cam.get("status") != "ready":
        raise RuntimeError(f"PC2 {camera_key} 未就绪: {cam}")
    return cam


class ChestStreamClient:
    def __init__(self, host: str, cam_meta: dict[str, Any], timeout_ms: int = 2000) -> None:
        self.host = host
        self.meta = cam_meta
        self.timeout_ms = timeout_ms
        self._lock = Lock()
        self.ctx = zmq.Context()
        self.sub_rgb = self.ctx.socket(zmq.SUB)
        self.sub_rgb.setsockopt(zmq.LINGER, 0)
        self.sub_rgb.setsockopt(zmq.SUBSCRIBE, b"")
        self.sub_rgb.setsockopt(zmq.CONFLATE, 1)
        self.sub_rgb.connect(f"tcp://{host}:{int(cam_meta['zmq_port'])}")

        self.sub_depth = None
        if cam_meta.get("enable_depth_zmq") and cam_meta.get("depth_zmq_port"):
            self.sub_depth = self.ctx.socket(zmq.SUB)
            self.sub_depth.setsockopt(zmq.LINGER, 0)
            self.sub_depth.setsockopt(zmq.SUBSCRIBE, b"")
            self.sub_depth.setsockopt(zmq.CONFLATE, 1)
            self.sub_depth.connect(f"tcp://{host}:{int(cam_meta['depth_zmq_port'])}")
        time.sleep(0.15)

    def grab(self, *, flush: bool = False, include_depth: bool = False) -> tuple[np.ndarray, bytes, float, np.ndarray | None]:
        with self._lock:
            if flush:
                try:
                    self.sub_rgb.recv(flags=zmq.NOBLOCK)
                except zmq.Again:
                    pass
                if include_depth and self.sub_depth is not None:
                    try:
                        self.sub_depth.recv(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        pass
            if not self.sub_rgb.poll(self.timeout_ms):
                raise TimeoutError("等待 chest_camera RGB 帧超时")
            rgb_bytes = self.sub_rgb.recv()
            rgb_ts = time.time()
            bgr = cv2.imdecode(np.frombuffer(rgb_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError("RGB JPEG 解码失败")
            depth_u16 = None
            if include_depth and self.sub_depth is not None and self.sub_depth.poll(400):
                d_bytes = self.sub_depth.recv()
                h, w = int(self.meta["depth_shape"][0]), int(self.meta["depth_shape"][1])
                if len(d_bytes) == h * w * 2:
                    depth_u16 = np.frombuffer(d_bytes, dtype="<u2").reshape(h, w).copy()
            return bgr, rgb_bytes, rgb_ts, depth_u16

    def close(self) -> None:
        with self._lock:
            self.sub_rgb.close()
            if self.sub_depth is not None:
                self.sub_depth.close()
            self.ctx.term()


class LowStateReader:
    def __init__(self) -> None:
        self._lock = Lock()
        self._sample: dict[str, Any] | None = None

    def update(self, msg: Any) -> None:
        now = time.time()
        sample = {
            "received_ts": now,
            "tick": int(msg.tick),
            "q": [float(msg.motor_state[i].q) for i in range(29)],
            "dq": [float(msg.motor_state[i].dq) for i in range(29)],
            "quaternion_wxyz": [float(v) for v in msg.imu_state.quaternion],
        }
        with self._lock:
            self._sample = sample

    def read(self) -> dict[str, Any]:
        with self._lock:
            if self._sample is None:
                raise TimeoutError("尚未收到 rt/lowstate")
            return dict(self._sample)


def deproject_pixel_depth(
    u: float,
    v: float,
    depth_u16: np.ndarray | None,
    depth_scale: float,
    intr: dict[str, Any],
) -> tuple[list[float] | None, float | None, int]:
    if depth_u16 is None:
        return None, None, 0
    h, w = depth_u16.shape
    ui, vi = int(round(u)), int(round(v))
    patch = depth_u16[max(0, vi - 3) : min(h, vi + 4), max(0, ui - 3) : min(w, ui + 4)]
    valid = patch[patch > 0].astype(np.float64) * depth_scale
    if valid.size == 0:
        return None, None, 0
    z = float(np.median(valid))
    x = (u - float(intr["cx"])) * z / float(intr["fx"])
    y = (v - float(intr["cy"])) * z / float(intr["fy"])
    return [round(x, 5), round(y, 5), round(z, 5)], round(z, 4), int(valid.size)


class TouchCalibApp:
    """Manages live/frozen view, multi-group dot clicks, fingertip touch recording, and solving."""

    def __init__(
        self,
        *,
        stream: ChestStreamClient,
        reader: LowStateReader,
        fk: G1FingertipFK,
        cam_meta: dict[str, Any],
        out_dir: Path,
        max_arm_speed: float = 0.08,
    ) -> None:
        self.stream = stream
        self.reader = reader
        self.fk = fk
        self.cam_meta = cam_meta
        self.intr = cam_meta["intrinsics"]
        self.K = np.array(
            [[self.intr["fx"], 0.0, self.intr["cx"]], [0.0, self.intr["fy"], self.intr["cy"]], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self.dist = np.asarray(self.intr.get("coeffs", [0.0, 0.0, 0.0, 0.0, 0.0]), dtype=np.float64)
        self.depth_scale = float(cam_meta.get("depth_scale", 0.001))
        self.out_dir = out_dir
        self.max_arm_speed = max_arm_speed

        self.stop_event = Event()
        self._lock = Lock()
        self.latest_live_jpeg: bytes | None = None

        # Multi-group state
        self.groups: list[dict[str, Any]] = []
        self.current_group: dict[str, Any] | None = None  # when frozen
        self.current_depth_u16: np.ndarray | None = None
        self.current_bgr: np.ndarray | None = None
        self.points: list[dict[str, Any]] = []  # flat list across all groups
        self.last_solution: dict[str, Any] | None = None

        self._preview_thread = Thread(target=self._preview_loop, name="touch-preview", daemon=True)

    def start(self) -> None:
        self._preview_thread.start()

    def _preview_loop(self) -> None:
        while not self.stop_event.is_set():
            t0 = time.monotonic()
            try:
                bgr, _raw, _ts, _d = self.stream.grab(flush=False, include_depth=False)
                vis = bgr.copy()
                h, w = vis.shape[:2]
                for frac in (1 / 3, 2 / 3):
                    cv2.line(vis, (int(w * frac), 0), (int(w * frac), h), (80, 80, 80), 1)
                    cv2.line(vis, (0, int(h * frac)), (w, int(h * frac)), (80, 80, 80), 1)
                cv2.rectangle(vis, (0, 0), (w, 28), (20, 40, 80), -1)
                cv2.putText(
                    vis,
                    "LIVE VIEW - Align whiteboard dots in frame, then click [Freeze Snapshot]",
                    (8, 19),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                ok, enc = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                if ok:
                    with self._lock:
                        self.latest_live_jpeg = enc.tobytes()
            except Exception:
                time.sleep(0.15)
                continue
            dt = time.monotonic() - t0
            if dt < 0.05:
                time.sleep(0.05 - dt)

    def _save_state(self) -> None:
        payload = {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "camera_meta": self.cam_meta,
            "tip_offset_in_wrist_m": RIGHT_MIDDLE_FINGERTIP_IN_WRIST_M.tolist(),
            "groups": self.groups,
            "points": self.points,
        }
        (self.out_dir / "touch_session.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    def freeze_snapshot(self) -> tuple[bool, str]:
        try:
            bgr, rgb_bytes, rgb_ts, depth_u16 = self.stream.grab(flush=True, include_depth=True)
            lowstate = self.reader.read()
        except Exception as exc:
            return False, f"抓帧或读关节状态失败：{exc}"

        gid = len(self.groups) + 1
        img_name = f"group_{gid:02d}.jpg"
        (self.out_dir / img_name).write_bytes(rgb_bytes)
        if depth_u16 is not None:
            np.save(self.out_dir / f"group_{gid:02d}_depth.npy", depth_u16)

        group = {
            "group_id": gid,
            "image": img_name,
            "captured_at": datetime.fromtimestamp(rgb_ts, tz=timezone.utc).isoformat(),
            "q_photo": lowstate["q"],
            "quat_photo": lowstate["quaternion_wxyz"],
            "tick_photo": lowstate["tick"],
            "has_depth": depth_u16 is not None,
        }
        with self._lock:
            self.groups.append(group)
            self.current_group = group
            self.current_bgr = bgr
            self.current_depth_u16 = depth_u16
            self._save_state()
        return True, f"已冻结第 {gid} 组画面！请在图上依次点击标记点中心（建议本组点 4-6 个）"

    def unfreeze(self) -> tuple[bool, str]:
        with self._lock:
            self.current_group = None
            self.current_bgr = None
            self.current_depth_u16 = None
        return True, "已回到实时预览。可挪动白板距离（如前移/后移 10 cm）后再点「冻结拍一张」采集下一组。"

    def add_clicked_dot(self, u: float, v: float) -> tuple[bool, str]:
        with self._lock:
            if self.current_group is None or self.current_bgr is None:
                return False, "请先点击「冻结拍一张」，再在冻结的照片上点击标记点。"
            h, w = self.current_bgr.shape[:2]
            if not (0 <= u < w and 0 <= v < h):
                return False, f"点击坐标超出画面 ({u:.1f}, {v:.1f})"
            p_opt, z_m, valid_cnt = deproject_pixel_depth(u, v, self.current_depth_u16, self.depth_scale, self.intr)
            pid = len(self.points) + 1
            pt = {
                "id": pid,
                "group_id": self.current_group["group_id"],
                "uv_px": [round(float(u), 2), round(float(v), 2)],
                "p_opt_depth_m": p_opt,
                "depth_m": z_m,
                "depth_valid_count": valid_cnt,
                "touched": False,
                "q_touch": None,
                "p_tip_torso_photo_m": None,
                "waist_compensation_mm": None,
            }
            self.points.append(pt)
            self._save_state()
        d_txt = f"深度 {z_m:.3f} m" if z_m is not None else "深度空(仅RGB也可用)"
        return True, f"已添加 #{pid} 点 ({u:.0f}, {v:.0f})，{d_txt}"

    def record_touch(self, point_id: int | None = None) -> tuple[bool, str]:
        try:
            lowstate = self.reader.read()
        except Exception as exc:
            return False, f"读取 rt/lowstate 失败：{exc}"

        arm_speed = float(np.max(np.abs(lowstate["dq"][22:29])))
        if arm_speed > self.max_arm_speed:
            return False, f"右手未静止（角速度 {arm_speed:.3f} > {self.max_arm_speed} rad/s），轻靠稳 1 秒再记录"

        with self._lock:
            target_pt = None
            if point_id is not None:
                for p in self.points:
                    if p["id"] == point_id:
                        target_pt = p
                        break
            else:
                for p in self.points:
                    if not p["touched"]:
                        target_pt = p
                        break
            if target_pt is None:
                return False, "当前没有待触碰的点（请先在冻结照片上点击添加标记点，或新建下一组）。"

            grp = next(g for g in self.groups if g["group_id"] == target_pt["group_id"])
            fk_res = self.fk.fingertip_in_photo_torso(grp["q_photo"], lowstate["q"])
            target_pt["touched"] = True
            target_pt["q_touch"] = lowstate["q"]
            target_pt["tick_touch"] = lowstate["tick"]
            target_pt["p_tip_torso_photo_m"] = fk_res["p_tip_torso_photo_m"]
            target_pt["p_tip_pelvis_m"] = fk_res["p_tip_pelvis_m"]
            target_pt["waist_compensation_mm"] = fk_res["waist_compensation_mm"]
            self._save_state()
            done_cnt = sum(1 for p in self.points if p["touched"])
            total_cnt = len(self.points)
            px, py, pz = fk_res["p_tip_torso_photo_m"]
            next_untouched = next((p["id"] for p in self.points if not p["touched"]), None)

        nxt_txt = f"下一个请碰 #{next_untouched}" if next_untouched is not None else "本组已全部碰完！可点「一键求解」或挪白板采下一组"
        return True, (
            f"已记录 #{target_pt['id']} 指尖坐标 ({px:+.3f}, {py:+.3f}, {pz:+.3f}) m "
            f"[腰补 {fk_res['waist_compensation_mm']:.1f} mm] | 进度 {done_cnt}/{total_cnt} | {nxt_txt}"
        )

    def undo_point(self) -> tuple[bool, str]:
        with self._lock:
            if not self.points:
                return False, "当前没有可撤销的点。"
            # If the last point is touched, untouch it first; if untouched, remove it
            last = self.points[-1]
            if last["touched"]:
                last["touched"] = False
                last["q_touch"] = None
                last["p_tip_torso_photo_m"] = None
                msg = f"已清空 #{last['id']} 的指尖触碰记录（点位保留，可重碰）。"
            else:
                self.points.pop()
                msg = f"已删除未触碰的 #{last['id']} 点。"
            self._save_state()
        return True, msg

    def delete_point(self, point_id: int) -> tuple[bool, str]:
        with self._lock:
            before = len(self.points)
            self.points = [p for p in self.points if p["id"] != point_id]
            if len(self.points) == before:
                return False, f"未找到 #{point_id}"
            for i, p in enumerate(self.points, start=1):
                p["id"] = i
            self._save_state()
        return True, f"已删除 #{point_id} 并重新编号，剩余 {len(self.points)} 个点。"

    def render_current_jpeg(self) -> bytes | None:
        with self._lock:
            if self.current_bgr is None or self.current_group is None:
                return self.latest_live_jpeg
            vis = self.current_bgr.copy()
            gid = self.current_group["group_id"]
            pts = [dict(p) for p in self.points if p["group_id"] == gid]
            next_id = next((p["id"] for p in self.points if not p["touched"]), None)

        h, w = vis.shape[:2]
        for p in pts:
            u, v = int(round(p["uv_px"][0])), int(round(p["uv_px"][1]))
            if p["touched"]:
                color = (40, 220, 60)  # green = done
                radius = 7
            elif p["id"] == next_id:
                color = (0, 60, 255)   # bright red = touch this one next!
                radius = 11
                cv2.circle(vis, (u, v), 18, (0, 140, 255), 2)
            else:
                color = (0, 210, 255)  # yellow = queued
                radius = 7
            cv2.circle(vis, (u, v), radius, color, -1)
            cv2.circle(vis, (u, v), radius, (20, 20, 20), 1)
            label = f"#{p['id']}" + (" OK" if p["touched"] else (" <-- TOUCH" if p["id"] == next_id else ""))
            cv2.putText(vis, label, (u + 10, v + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA)

        cv2.rectangle(vis, (0, 0), (w, 28), (20, 90, 40), -1)
        banner = f"FROZEN GROUP {gid} | Click dots on image -> Touch red circle -> Press SPACE"
        cv2.putText(vis, banner, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
        ok, enc = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        return enc.tobytes() if ok else None

    def solve(self) -> tuple[bool, dict[str, Any]]:
        with self._lock:
            done_pts = [dict(p) for p in self.points if p["touched"] and p["p_tip_torso_photo_m"] is not None]
        if len(done_pts) < 4:
            return False, {"error": f"已完成触碰的点不足（当前 {len(done_pts)} 个，至少需要 4 个，推荐 6-10 个）"}

        pts_torso = np.array([p["p_tip_torso_photo_m"] for p in done_pts], dtype=np.float64)
        uvs = np.array([p["uv_px"] for p in done_pts], dtype=np.float64)
        pts_opt = [
            None if p["p_opt_depth_m"] is None else np.asarray(p["p_opt_depth_m"], dtype=np.float64)
            for p in done_pts
        ]
        try:
            res = solve_touch_points_core(pts_torso, uvs, pts_opt, self.K, self.dist)
        except Exception as exc:
            return False, {"error": str(exc)}

        # Map original point IDs back into per_point
        for item, p in zip(res["per_point"], done_pts):
            item["point_id"] = p["id"]
            item["group_id"] = p["group_id"]

        output = {
            "calibrated_at": datetime.now(timezone.utc).isoformat(),
            "method": "whiteboard_dot_fingertip_touch",
            "session_dir": str(self.out_dir),
            "camera_key": "chest_camera",
            "camera_serial": self.cam_meta.get("serial_number"),
            "parent_frame": "torso_link",
            "fingertip_site": "right_middle_fingertip",
            "tip_offset_in_wrist_m": RIGHT_MIDDLE_FINGERTIP_IN_WRIST_M.tolist(),
            "optical_rpy_rad": list(OPTICAL_RPY_RAD),
            "torso_to_chest_link": res["torso_to_chest_link"],
            "T_torso_from_optical": res["T_torso_from_optical"].tolist(),
            "intrinsics": self.intr,
            "metrics": res["metrics"],
            "per_point": res["per_point"],
        }
        out_path = self.out_dir / "chest_extrinsics.json"
        out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        with self._lock:
            self.last_solution = output
        print_solution_summary(output, out_path)
        return True, output

    def ui_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "frozen": self.current_group is not None,
                "current_group_id": None if self.current_group is None else self.current_group["group_id"],
                "num_groups": len(self.groups),
                "points": [
                    {
                        "id": p["id"],
                        "group_id": p["group_id"],
                        "uv": p["uv_px"],
                        "depth_m": p["depth_m"],
                        "touched": p["touched"],
                        "p_torso": None if p["p_tip_torso_photo_m"] is None else [round(x, 3) for x in p["p_tip_torso_photo_m"]],
                        "waist_comp_mm": p["waist_compensation_mm"],
                    }
                    for p in self.points
                ],
                "next_touch_id": next((p["id"] for p in self.points if not p["touched"]), None),
                "solution": None if self.last_solution is None else {
                    "torso_to_chest_link": self.last_solution["torso_to_chest_link"],
                    "metrics": self.last_solution["metrics"],
                    "per_point": self.last_solution["per_point"],
                    "saved_path": str(self.out_dir / "chest_extrinsics.json"),
                },
            }


def print_solution_summary(output: dict[str, Any], out_path: Path) -> None:
    link = output["torso_to_chest_link"]
    m = output["metrics"]
    print("\n================ 方案A 胸口相机标定结果 ================")
    print(f"点数：{m['num_points']} | 初始化：{m['init_method']} | 最小3D展宽：{m['min_3d_spread_mm']} mm")
    if m["nearly_coplanar"]:
        print("提示：当前标定点接近共面，建议把白板挪近/挪远 10 cm 再补一组 3-4 个点以进一步压低深度误差。")
    print(f"torso_link -> chest_link:")
    print(f"  xyz (m)   = {link['xyz_m']}")
    print(f"  rpy (deg) = {link['rpy_deg']}  (pitch 负值=向上仰)")
    print(f"2D 重投影误差：RMS = {m['reproj_rms_px']} px, Max = {m['reproj_max_px']} px")
    if m["train_3d_mean_mm"] is not None:
        print(f"3D 位置误差（深度 vs 指尖FK）：Mean = {m['train_3d_mean_mm']} mm, Max = {m['train_3d_max_mm']} mm")
        print(f"深度流偏差 (Depth - FK_Z)：均值 {m['depth_minus_fk_z_mean_mm']:+.2f} mm, 标准差 {m['depth_minus_fk_z_std_mm']:.2f} mm")
    if m["loocv_reproj_mean_px"] is not None:
        print(f"留一法 LOOCV：重投影 {m['loocv_reproj_mean_px']} px | 3D Mean = {m['loocv_3d_mean_mm']} mm, Max = {m['loocv_3d_max_mm']} mm")
    print(f"已保存：{out_path}")
    print("========================================================\n", flush=True)


WEB_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>G1 胸口相机 - 白板贴点+手指轻触标定</title>
<style>
  body { background:#0f172a; color:#f1f5f9; font-family:system-ui,sans-serif; margin:16px; }
  .wrap { display:flex; gap:18px; flex-wrap:wrap; align-items:flex-start; justify-content:center; }
  .left { text-align:center; }
  canvas, img { border:2px solid #475569; border-radius:8px; cursor:crosshair; background:#000; max-width:96vw; height:auto; }
  .btns { margin:10px 0; display:flex; gap:10px; justify-content:center; flex-wrap:wrap; }
  button { font-size:15px; padding:9px 16px; border:none; border-radius:6px; cursor:pointer; font-weight:600; color:#fff; }
  .b-freeze { background:#2563eb; }
  .b-live { background:#475569; }
  .b-touch { background:#16a34a; }
  .b-undo { background:#d97706; }
  .b-solve { background:#9333ea; }
  .panel { width:420px; max-width:96vw; background:#1e293b; border-radius:8px; padding:14px; font-size:13px; }
  #msg { padding:8px 10px; background:#0f172a; border-radius:6px; font-family:monospace; color:#86efac; margin-bottom:10px; min-height:20px; }
  table { width:100%; border-collapse:collapse; font-family:monospace; font-size:12px; }
  th, td { border-bottom:1px solid #334155; padding:4px 5px; text-align:left; }
  .done { color:#4ade80; }
  .next { color:#fb7185; font-weight:bold; }
  .sol { margin-top:10px; padding:10px; background:#0f172a; border-radius:6px; font-family:monospace; white-space:pre-wrap; font-size:12px; color:#bae6fd; }
  .del { background:#dc2626; padding:2px 6px; font-size:11px; border-radius:4px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="left">
    <h3 style="margin:0 0 8px 0;">G1 胸口相机标定（方案A：白板贴点 + 右手中指轻触）</h3>
    <img id="view" width="640" height="480" />
    <div id="fps" style="font-size:12px;color:#94a3b8;margin-top:4px;">连接中...</div>
    <div class="btns">
      <button class="b-freeze" onclick="post('/freeze')">1. 冻结拍一张</button>
      <button class="b-touch" onclick="post('/touch')">2. 记录指尖触碰 (Space)</button>
      <button class="b-live" onclick="post('/unfreeze')">新建下一组 (解冻)</button>
      <button class="b-undo" onclick="post('/undo')">撤销 (U)</button>
      <button class="b-solve" onclick="post('/solve')">3. 一键求解外参</button>
    </div>
  </div>
  <div class="panel">
    <div id="msg">步骤：1) 看实时图确认高位贴纸全在视野内 → 2) 点「冻结拍一张」 → 3) 鼠标在图上点出各标记点 → 4) 牵右手中指尖依次轻碰红圈点并按空格 → 5) 点「一键求解」</div>
    <div id="summary" style="margin-bottom:8px;color:#cbd5e1;"></div>
    <table>
      <thead><tr><th>#</th><th>组</th><th>像素 (u,v)</th><th>深度</th><th>状态</th><th></th></tr></thead>
      <tbody id="pts"></tbody>
    </table>
    <div id="sol" class="sol" style="display:none;"></div>
  </div>
</div>
<script>
const img = document.getElementById('view');
const msgEl = document.getElementById('msg');
const fpsEl = document.getElementById('fps');
let frames = 0, lastT = performance.now(), busy = false;

async function pullFrame() {
  if (busy) return;
  busy = true;
  try {
    const r = await fetch('/frame.jpg?t=' + Date.now(), {cache:'no-store'});
    if (r.ok) {
      const blob = await r.blob();
      const url = URL.createObjectURL(blob);
      const old = img.src;
      img.onload = () => {
        if (old && old.startsWith('blob:')) URL.revokeObjectURL(old);
        frames++;
        const now = performance.now();
        if (now - lastT >= 1000) {
          fpsEl.textContent = (frames * 1000 / (now - lastT)).toFixed(1) + ' fps (零缓冲延迟)';
          frames = 0; lastT = now;
        }
        busy = false;
        setTimeout(pullFrame, 20);
      };
      img.onerror = () => { busy = false; setTimeout(pullFrame, 200); };
      img.src = url;
      return;
    }
  } catch (e) {}
  busy = false;
  setTimeout(pullFrame, 250);
}
pullFrame();

img.addEventListener('click', async (e) => {
  const rect = img.getBoundingClientRect();
  const u = (e.clientX - rect.left) * (640.0 / rect.width);
  const v = (e.clientY - rect.top) * (480.0 / rect.height);
  await post('/add_dot', {u, v});
});

async function post(url, payload=null) {
  const opts = {method:'POST', headers:{'Content-Type':'application/json'}};
  if (payload !== null) opts.body = JSON.stringify(payload);
  const r = await fetch(url, opts);
  const d = await r.json();
  msgEl.textContent = d.message || (d.ok ? 'OK' : '失败');
  msgEl.style.color = d.ok ? '#86efac' : '#fca5a5';
  await refreshState();
}

async function delPt(id) {
  await post('/delete_point', {id});
}

async function refreshState() {
  const r = await fetch('/state', {cache:'no-store'});
  const s = await r.json();
  const done = s.points.filter(p => p.touched).length;
  document.getElementById('summary').textContent =
    `模式: ${s.frozen ? '冻结第 ' + s.current_group_id + ' 组 (可点图添加点)' : '实时预览'} | 已触碰: ${done}/${s.points.length} | 下一个触碰: ${s.next_touch_id ? '#' + s.next_touch_id : '无'}`;
  const tb = document.getElementById('pts');
  tb.innerHTML = '';
  for (const p of s.points) {
    const tr = document.createElement('tr');
    const cls = p.touched ? 'done' : (p.id === s.next_touch_id ? 'next' : '');
    const st = p.touched ? '已碰' : (p.id === s.next_touch_id ? '← 请碰' : '待碰');
    tr.innerHTML = `<td class="${cls}">#${p.id}</td><td>G${p.group_id}</td><td>${Math.round(p.uv[0])},${Math.round(p.uv[1])}</td><td>${p.depth_m !== null ? p.depth_m.toFixed(3)+'m' : '-'}</td><td class="${cls}">${st}</td><td><button class="del" onclick="delPt(${p.id})">删</button></td>`;
    tb.appendChild(tr);
  }
  const solEl = document.getElementById('sol');
  if (s.solution) {
    const l = s.solution.torso_to_chest_link;
    const m = s.solution.metrics;
    let txt = `保存路径: ${s.solution.saved_path}\n`;
    txt += `torso -> chest_link:\n  xyz(m)  = [${l.xyz_m.join(', ')}]\n  rpy(deg)= [${l.rpy_deg.join(', ')}]\n`;
    txt += `重投影 RMS = ${m.reproj_rms_px} px (Max ${m.reproj_max_px} px)\n`;
    if (m.train_3d_mean_mm !== null) txt += `3D 深度误差 Mean = ${m.train_3d_mean_mm} mm (Max ${m.train_3d_max_mm} mm)\n`;
    if (m.loocv_reproj_mean_px !== null) txt += `LOOCV: ${m.loocv_reproj_mean_px} px | 3D ${m.loocv_3d_mean_mm} mm\n`;
    if (m.nearly_coplanar) txt += `提示: 当前点接近共面，建议挪白板 10cm 补采 3-4 点。\n`;
    txt += `\n逐点误差:\n`;
    for (const pp of s.solution.per_point) {
      txt += `  #${pp.point_id}(G${pp.group_id}): ${pp.reproj_err_px}px | 3D=${pp.err_3d_mm ?? '-'}mm | Z(FK=${pp.fk_z_m},D=${pp.depth_z_m ?? '-'})\n`;
    }
    solEl.textContent = txt;
    solEl.style.display = 'block';
  }
}
refreshState();

document.addEventListener('keydown', (e) => {
  if (e.code === 'Space' || e.code === 'Enter') { e.preventDefault(); post('/touch'); }
  else if (e.key === 'u' || e.key === 'U') { post('/undo'); }
});
</script>
</body>
</html>
"""


def start_web_server(app: TouchCalibApp, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self) -> None:
            super().setup()
            try:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass

        def log_message(self, _fmt: str, *_args: Any) -> None:
            pass

        def _send_json(self, obj: dict[str, Any], code: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                body = WEB_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/frame.jpg":
                jpg = app.render_current_jpeg()
                if jpg is None:
                    self.send_response(503)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(jpg)
                return
            if path == "/state":
                self._send_json(app.ui_state())
                return
            self.send_error(404)

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8")) if raw else {}
            except json.JSONDecodeError:
                data = {}

            if path == "/freeze":
                ok, msg = app.freeze_snapshot()
                print(f"  {msg}", flush=True)
                self._send_json({"ok": ok, "message": msg})
            elif path == "/unfreeze":
                ok, msg = app.unfreeze()
                print(f"  {msg}", flush=True)
                self._send_json({"ok": ok, "message": msg})
            elif path == "/add_dot":
                ok, msg = app.add_clicked_dot(float(data["u"]), float(data["v"]))
                print(f"  {msg}", flush=True)
                self._send_json({"ok": ok, "message": msg})
            elif path == "/touch":
                ok, msg = app.record_touch(data.get("id"))
                print(f"  {msg}", flush=True)
                self._send_json({"ok": ok, "message": msg})
            elif path == "/undo":
                ok, msg = app.undo_point()
                print(f"  {msg}", flush=True)
                self._send_json({"ok": ok, "message": msg})
            elif path == "/delete_point":
                ok, msg = app.delete_point(int(data["id"]))
                print(f"  {msg}", flush=True)
                self._send_json({"ok": ok, "message": msg})
            elif path == "/solve":
                ok, res = app.solve()
                msg = (
                    f"求解成功！RMS={res['metrics']['reproj_rms_px']}px, 3D={res['metrics']['train_3d_mean_mm']}mm"
                    if ok
                    else f"求解失败：{res.get('error')}"
                )
                self._send_json({"ok": ok, "message": msg, "solution": res if ok else None})
            else:
                self.send_error(404)

    class ReuseServer(ThreadingHTTPServer):
        allow_reuse_address = True

    server = ReuseServer(("0.0.0.0", port), Handler)
    Thread(target=server.serve_forever, name="touch-web", daemon=True).start()
    return server


def run_self_test() -> int:
    rng = np.random.default_rng(7)
    K = np.array([[604.14, 0.0, 324.60], [0.0, 603.15, 248.40], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros(5, dtype=np.float64)

    # True torso -> chest_link (pitched up 22 deg) -> chest_optical
    R_link_true = Rotation.from_euler("xyz", [0.01, math.radians(-22.0), -0.02]).as_matrix()
    t_link_true = np.array([0.095, 0.025, 0.290])
    T_tc_true = make_T(R_link_true @ R_LINK_FROM_OPTICAL, t_link_true)
    T_ct_true = inv_T(T_tc_true)

    # 9 points on 2 whiteboard depths (6 at x=0.45m, 3 at x=0.35m)
    pts_torso = np.array([
        [0.45, -0.15, 0.42], [0.45, 0.00, 0.42], [0.45, 0.15, 0.42],
        [0.45, -0.15, 0.56], [0.45, 0.00, 0.56], [0.45, 0.15, 0.56],
        [0.35, -0.10, 0.44], [0.35, 0.05, 0.48], [0.35, 0.12, 0.54],
    ], dtype=np.float64)

    pts_cam = (T_ct_true[:3, :3] @ pts_torso.T).T + T_ct_true[:3, 3]
    uvs = project_points(pts_torso, T_ct_true, K, dist) + rng.normal(0.0, 0.5, size=(len(pts_torso), 2))
    # Simulate noisy depth (3 mm std)
    pts_opt_depth = [p + rng.normal(0.0, 0.003, size=3) for p in pts_cam]

    res = solve_touch_points_core(pts_torso, uvs, pts_opt_depth, K, dist)
    T_est = res["T_torso_from_optical"]
    pos_err_mm = float(np.linalg.norm(T_est[:3, 3] - T_tc_true[:3, 3]) * 1000.0)
    rot_err_deg = float(np.degrees(Rotation.from_matrix(T_est[:3, :3].T @ T_tc_true[:3, :3]).magnitude()))
    print(
        f"[SELF-TEST PASS] init={res['metrics']['init_method']} reproj={res['metrics']['reproj_rms_px']}px "
        f"LOOCV_3D={res['metrics']['loocv_3d_mean_mm']}mm | "
        f"cam_pos_err={pos_err_mm:.2f} mm, cam_rot_err={rot_err_deg:.3f} deg"
    )
    assert pos_err_mm < 5.0 and rot_err_deg < 0.8
    return 0


def solve_offline(session_dir: Path) -> int:
    data = json.loads((session_dir / "touch_session.json").read_text(encoding="utf-8"))
    cam_meta = data["camera_meta"]
    intr = cam_meta["intrinsics"]
    K = np.array([[intr["fx"], 0.0, intr["cx"]], [0.0, intr["fy"], intr["cy"]], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.asarray(intr.get("coeffs", [0.0, 0.0, 0.0, 0.0, 0.0]), dtype=np.float64)
    done_pts = [p for p in data["points"] if p.get("touched") and p.get("p_tip_torso_photo_m") is not None]
    pts_torso = np.array([p["p_tip_torso_photo_m"] for p in done_pts], dtype=np.float64)
    uvs = np.array([p["uv_px"] for p in done_pts], dtype=np.float64)
    pts_opt = [None if p["p_opt_depth_m"] is None else np.asarray(p["p_opt_depth_m"], dtype=np.float64) for p in done_pts]
    res = solve_touch_points_core(pts_torso, uvs, pts_opt, K, dist)
    for item, p in zip(res["per_point"], done_pts):
        item["point_id"] = p["id"]
        item["group_id"] = p["group_id"]
    output = {
        "calibrated_at": datetime.now(timezone.utc).isoformat(),
        "method": "whiteboard_dot_fingertip_touch",
        "session_dir": str(session_dir),
        "camera_key": "chest_camera",
        "camera_serial": cam_meta.get("serial_number"),
        "parent_frame": "torso_link",
        "fingertip_site": "right_middle_fingertip",
        "tip_offset_in_wrist_m": data.get("tip_offset_in_wrist_m", RIGHT_MIDDLE_FINGERTIP_IN_WRIST_M.tolist()),
        "optical_rpy_rad": list(OPTICAL_RPY_RAD),
        "torso_to_chest_link": res["torso_to_chest_link"],
        "T_torso_from_optical": res["T_torso_from_optical"].tolist(),
        "intrinsics": intr,
        "metrics": res["metrics"],
        "per_point": res["per_point"],
    }
    out_path = session_dir / "chest_extrinsics.json"
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print_solution_summary(output, out_path)
    return 0


def local_ip_hint() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("192.168.123.164", 60000))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "192.168.123.88"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-host", default="192.168.123.164")
    parser.add_argument("--meta-port", type=int, default=60000)
    parser.add_argument("--camera-key", default="chest_camera")
    parser.add_argument("--interface", default="enP2p1s0")
    parser.add_argument("--web-port", type=int, default=8099)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--solve", type=Path, help="对已有 touch-calib 会话目录离线重新求解")
    parser.add_argument("--self-test", action="store_true", help="运行合成真值自检")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()
    if args.solve is not None:
        return solve_offline(args.solve.resolve())

    out_dir = args.output_dir or (
        Path.cwd() / "sessions" / f"touch-calib-{datetime.now().strftime('%Y%m%dT%H%M%S')}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] 连接 PC2 {args.camera_host}:{args.meta_port} ({args.camera_key}) ...")
    cam_meta = fetch_camera_meta(args.camera_host, args.meta_port, args.camera_key)
    intr = cam_meta["intrinsics"]
    print(f"      OK: serial={cam_meta.get('serial_number')} rgb=:{cam_meta['zmq_port']} depth=:{cam_meta.get('depth_zmq_port')} {intr['width']}x{intr['height']}")

    print(f"[2/3] 加载 Pinocchio 模型与只读 rt/lowstate ({args.interface}) ...")
    from hpr_bp_g1.runtime.arm_sdk import lowstate_subscription

    fk = G1FingertipFK()
    reader = LowStateReader()
    stream = ChestStreamClient(args.camera_host, cam_meta)
    app = TouchCalibApp(stream=stream, reader=reader, fk=fk, cam_meta=cam_meta, out_dir=out_dir)

    server = None
    try:
        with lowstate_subscription(args.interface, reader.update):
            t0 = time.time()
            while time.time() - t0 < 3.0:
                try:
                    reader.read()
                    break
                except TimeoutError:
                    time.sleep(0.05)
            st0 = reader.read()
            print(f"      OK: 收到 rt/lowstate (tick={st0['tick']})")

            app.start()
            server = start_web_server(app, args.web_port)
            ip = local_ip_hint()
            print(f"[3/3] 会话目录：{out_dir}")
            print(f"\n>>> 请在任意浏览器打开（零延迟画面 + 鼠标点选 + 一键求解）：")
            print(f"    http://{ip}:{args.web_port}\n")
            print("终端快捷键（与网页按钮同步生效）：")
            print("  f + 回车   冻结拍一张")
            print("  直接回车   记录当前指尖触碰点")
            print("  s + 回车   一键求解外参")
            print("  q + 回车   退出\n")

            while not app.stop_event.is_set():
                try:
                    cmd = input("[终端] 回车记录触碰 / f冻结 / s求解 / q退出 > ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    break
                if cmd in ("q", "quit", "exit"):
                    break
                elif cmd in ("f", "freeze"):
                    _, msg = app.freeze_snapshot()
                    print(f"  {msg}")
                elif cmd == "":
                    _, msg = app.record_touch()
                    print(f"  {msg}")
                elif cmd in ("s", "solve"):
                    ok, res = app.solve()
                    if not ok:
                        print(f"  [失败] {res.get('error')}")
                elif cmd in ("u", "undo"):
                    _, msg = app.undo_point()
                    print(f"  {msg}")
                else:
                    print("  支持：直接回车记录触碰 / f冻结 / u撤销 / s求解 / q退出")
    finally:
        app.stop_event.set()
        if app._preview_thread.is_alive():
            app._preview_thread.join(timeout=1.5)
        if server is not None:
            server.shutdown()
            server.server_close()
        stream.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
