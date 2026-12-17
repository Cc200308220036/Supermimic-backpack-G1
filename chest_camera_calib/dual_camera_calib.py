#!/usr/bin/env python3
"""Dual-Camera Whiteboard Calibration for Unitree G1 chest_camera (via calibrated head_camera).

Zero arm movement, zero robot actuation, 100% immune to gantry/body sway!
Strictly READ-ONLY on PC2 camera ZMQ (head_camera :55555 + chest_camera :55558).

Setup:
  1. Print 2 copies of g1_whiteboard_charuco_A4.pdf at 100% / Actual Size (5x5, 36mm/27mm, 180x180mm).
  2. Tape TOP board high on a flat vertical whiteboard (visible to chest_camera :55558) and
     BOTTOM board low on the same whiteboard (visible to head_camera :55555), upright & vertically aligned.
  3. Measure vertical distance dy_mm from TOP grid top-edge to BOTTOM grid top-edge
     (= pure white gap between the two black grids + 180.0 mm).
  4. Run this script on Thor, open http://192.168.123.88:8099 in any browser, fill dy_mm,
     capture 3-6 pairs (slightly shifting/angling the whiteboard if convenient), and click Solve!

Run on Thor:
  ~/src/agent-harness/.pixi/envs/backpack/bin/python dual_camera_calib.py
  ~/src/agent-harness/.pixi/envs/backpack/bin/python dual_camera_calib.py --self-test
  ~/src/agent-harness/.pixi/envs/backpack/bin/python dual_camera_calib.py --solve sessions/dual-calib-... --dy-mm 600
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

OPTICAL_RPY_RAD = (-math.pi / 2.0, 0.0, -math.pi / 2.0)
R_LINK_FROM_OPTICAL = np.array(
    [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
    dtype=np.float64,
)

BOARD_PRESETS: dict[str, dict[str, Any]] = {
    "whiteboard": {
        "squares_x": 5,
        "squares_y": 5,
        "square_length_m": 0.036,
        "marker_length_m": 0.027,
        "dict_name": "DICT_4X4_50",
        "legacy": False,
        "min_corners": 8,
    },
    "hand_page1": {
        "squares_x": 5,
        "squares_y": 5,
        "square_length_m": 0.020,
        "marker_length_m": 0.015,
        "dict_name": "DICT_4X4_50",
        "legacy": False,
        "min_corners": 8,
    },
    "hand_page2": {
        "squares_x": 4,
        "squares_y": 4,
        "square_length_m": 0.018,
        "marker_length_m": 0.0135,
        "dict_name": "DICT_4X4_50",
        "legacy": False,
        "min_corners": 5,
    },
}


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


def average_se3(transforms: list[np.ndarray]) -> np.ndarray:
    R_sum = sum(T[:3, :3] for T in transforms)
    U, _, Vt = np.linalg.svd(R_sum)
    R_mean = U @ Vt
    if np.linalg.det(R_mean) < 0:
        U[:, -1] *= -1
        R_mean = U @ Vt
    t_mean = np.mean([T[:3, 3] for T in transforms], axis=0)
    return make_T(R_mean, t_mean)


def rot_to_rpy_xyz(R: np.ndarray) -> tuple[float, float, float]:
    rpy = Rotation.from_matrix(R).as_euler("xyz", degrees=False)
    return (float(rpy[0]), float(rpy[1]), float(rpy[2]))


def T_bot_from_top_matrix(dy_up_m: float, dx_right_m: float = 0.0) -> np.ndarray:
    """Rigid transform T_{bottom_board <- top_board} for coplanar upright boards on a vertical whiteboard.

    OpenCV CharucoBoard frame (facing the board from camera):
      +X = right, +Y = down, +Z = into whiteboard.
    Top board is ABOVE bottom board by dy_up_m (>0) and shifted RIGHT by dx_right_m:
      Origin of top board expressed in bottom board frame = (+dx_right_m, -dy_up_m, 0).
    """
    return make_T(np.eye(3, dtype=np.float64), np.array([dx_right_m, -dy_up_m, 0.0], dtype=np.float64))


def load_urdf_head_and_d455() -> tuple[np.ndarray, np.ndarray | None]:
    """Return (T_{torso_link <- head_optical}, T_{torso_link <- d455_link or None}) from G1 URDF."""
    import pinocchio as pin
    from hpr_bp_g1.config import robot_model_paths
    from hpr_bp_g1.motion.robot import RobotDescription

    urdf_path, _ = robot_model_paths("g1-bp")
    robot = RobotDescription.load(urdf_path.with_name("robot.json"))
    head = robot.camera("head")
    model = pin.buildModelFromUrdf(str(urdf_path))
    data = model.createData()
    pin.framesForwardKinematics(model, data, pin.neutral(model))

    torso_id = model.getFrameId("torso_link")
    head_id = model.getFrameId(head.frame)
    T_torso_head_link = data.oMf[torso_id].actInv(data.oMf[head_id]).homogeneous.copy()
    R_head_from_opt = pin.rpy.rpyToMatrix(*head.optical_rpy_rad)
    T_torso_head_opt = T_torso_head_link @ make_T(R_head_from_opt, np.zeros(3))

    T_torso_d455 = None
    if model.existFrame("d455_link"):
        d455_id = model.getFrameId("d455_link")
        T_torso_d455 = data.oMf[torso_id].actInv(data.oMf[d455_id]).homogeneous.copy()
    return T_torso_head_opt, T_torso_d455


def project_pts(pts_cam: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    proj, _ = cv2.projectPoints(
        pts_cam.reshape(-1, 1, 3),
        np.zeros((3, 1), dtype=np.float64),
        np.zeros((3, 1), dtype=np.float64),
        K,
        dist,
    )
    return proj.reshape(-1, 2)


def solve_dual_camera_core(
    frames: list[dict[str, Any]],
    K_head: np.ndarray,
    dist_head: np.ndarray,
    K_chest: np.ndarray,
    dist_chest: np.ndarray,
    dy_up_m: float,
    dx_right_m: float = 0.0,
) -> dict[str, Any]:
    """Solve T_{head_optical <- chest_optical} via SE(3) init + global 2D reprojection BA."""
    if not frames:
        raise ValueError("至少需要 1 组双相机观测（建议 3-6 组）")
    if dy_up_m <= 0.05:
        raise ValueError(f"上下间距 dy_up_m ({dy_up_m*1000:.1f} mm) 无效，请填写两板黑格顶边到顶边的竖直距离（通常 400–1000 mm）")

    T_bot_from_top = T_bot_from_top_matrix(dy_up_m, dx_right_m)
    T_top_from_bot = inv_T(T_bot_from_top)

    T_hc_per_frame: list[np.ndarray] = []
    T_hb_list: list[np.ndarray] = []
    T_ct_list: list[np.ndarray] = []
    for f in frames:
        R_hb, _ = cv2.Rodrigues(np.asarray(f["head"]["rvec"], dtype=np.float64))
        T_hb = make_T(R_hb, np.asarray(f["head"]["tvec"], dtype=np.float64))
        R_ct, _ = cv2.Rodrigues(np.asarray(f["chest"]["rvec"], dtype=np.float64))
        T_ct = make_T(R_ct, np.asarray(f["chest"]["tvec"], dtype=np.float64))
        T_hb_list.append(T_hb)
        T_ct_list.append(T_ct)
        # T_{head <- chest} = T_{head <- bot} @ T_{bot <- top} @ inv(T_{chest <- top})
        T_hc_per_frame.append(T_hb @ T_bot_from_top @ inv_T(T_ct))

    T_hc_init = average_se3(T_hc_per_frame)

    # Inter-frame dispersion before BA (great diagnostic for whiteboard flatness / measurement consistency)
    pos_diffs_mm = [float(np.linalg.norm(T[:3, 3] - T_hc_init[:3, 3]) * 1000.0) for T in T_hc_per_frame]
    rot_diffs_deg = [
        float(np.degrees(Rotation.from_matrix(T[:3, :3].T @ T_hc_init[:3, :3]).magnitude()))
        for T in T_hc_per_frame
    ]

    # Global 2D reprojection BA over T_{head <- chest} (6 DoF) and each frame's T_{head <- bot} (6*K DoF)
    p0 = np.concatenate([pack_se3(T_hc_init)] + [pack_se3(T) for T in T_hb_list])

    obj_head_list = [np.asarray(f["head"]["obj_pts_m"], dtype=np.float64) for f in frames]
    img_head_list = [np.asarray(f["head"]["img_pts_px"], dtype=np.float64) for f in frames]
    obj_chest_list = [np.asarray(f["chest"]["obj_pts_m"], dtype=np.float64) for f in frames]
    img_chest_list = [np.asarray(f["chest"]["img_pts_px"], dtype=np.float64) for f in frames]

    def residuals(vec: np.ndarray) -> np.ndarray:
        T_hc = unpack_se3(vec[:6])
        T_ch = inv_T(T_hc)
        res = []
        for k in range(len(frames)):
            T_hb = unpack_se3(vec[6 + 6 * k : 12 + 6 * k])
            pts_h = (T_hb[:3, :3] @ obj_head_list[k].T).T + T_hb[:3, 3]
            res.append((project_pts(pts_h, K_head, dist_head) - img_head_list[k]).ravel())

            # T_{chest <- top} = T_{chest <- head} @ T_{head <- bot} @ T_{bot <- top}
            T_ct = T_ch @ T_hb @ T_bot_from_top
            pts_c = (T_ct[:3, :3] @ obj_chest_list[k].T).T + T_ct[:3, 3]
            res.append((project_pts(pts_c, K_chest, dist_chest) - img_chest_list[k]).ravel())
        return np.concatenate(res)

    opt = least_squares(residuals, p0, loss="soft_l1", f_scale=1.5, max_nfev=2000)
    T_hc_opt = unpack_se3(opt.x[:6])
    T_ch_opt = inv_T(T_hc_opt)

    head_errs, chest_errs = [], []
    per_frame_diag = []
    for k in range(len(frames)):
        T_hb = unpack_se3(opt.x[6 + 6 * k : 12 + 6 * k])
        pts_h = (T_hb[:3, :3] @ obj_head_list[k].T).T + T_hb[:3, 3]
        eh = np.linalg.norm(project_pts(pts_h, K_head, dist_head) - img_head_list[k], axis=1)
        head_errs.append(eh)

        T_ct = T_ch_opt @ T_hb @ T_bot_from_top
        pts_c = (T_ct[:3, :3] @ obj_chest_list[k].T).T + T_ct[:3, 3]
        ec = np.linalg.norm(project_pts(pts_c, K_chest, dist_chest) - img_chest_list[k], axis=1)
        chest_errs.append(ec)

        # Normal parallelism between raw PnP top & bottom boards under T_hc_opt
        n_bot_in_head = T_hb_list[k][:3, 2]
        n_top_in_head = (T_hc_opt[:3, :3] @ T_ct_list[k][:3, 2])
        cos_ang = max(-1.0, min(1.0, float(np.dot(n_bot_in_head, n_top_in_head))))
        parallel_err_deg = math.degrees(math.acos(cos_ang))

        per_frame_diag.append({
            "pair_id": frames[k].get("pair_id", k + 1),
            "head_rms_px": round(float(np.sqrt(np.mean(eh ** 2))), 2),
            "chest_rms_px": round(float(np.sqrt(np.mean(ec ** 2))), 2),
            "board_parallel_diff_deg": round(parallel_err_deg, 2),
            "head_dist_m": round(float(T_hb_list[k][2, 3]), 3),
            "chest_dist_m": round(float(T_ct_list[k][2, 3]), 3),
        })

    eh_all = np.concatenate(head_errs)
    ec_all = np.concatenate(chest_errs)
    return {
        "T_head_from_chest_optical": T_hc_opt,
        "metrics": {
            "num_pairs": len(frames),
            "dy_up_mm": round(dy_up_m * 1000.0, 2),
            "dx_right_mm": round(dx_right_m * 1000.0, 2),
            "head_reproj_rms_px": round(float(np.sqrt(np.mean(eh_all ** 2))), 3),
            "chest_reproj_rms_px": round(float(np.sqrt(np.mean(ec_all ** 2))), 3),
            "inter_frame_pos_max_diff_mm": round(float(max(pos_diffs_mm)), 2),
            "inter_frame_rot_max_diff_deg": round(float(max(rot_diffs_deg)), 2),
            "max_board_parallel_diff_deg": round(max(d["board_parallel_diff_deg"] for d in per_frame_diag), 2),
        },
        "per_frame": per_frame_diag,
    }


def fetch_all_camera_meta(host: str, meta_port: int, timeout_ms: int = 3000) -> tuple[dict[str, Any], dict[str, Any]]:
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
    for key in ("head_camera", "chest_camera"):
        c = raw.get(key)
        if not isinstance(c, dict) or c.get("status") != "ready" or not c.get("enable_zmq"):
            raise RuntimeError(f"PC2 {key} 未就绪: {c}")
    return raw["head_camera"], raw["chest_camera"]


def build_board(spec: dict[str, Any]):
    dict_id = getattr(cv2.aruco, spec["dict_name"])
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    board = cv2.aruco.CharucoBoard(
        (int(spec["squares_x"]), int(spec["squares_y"])),
        float(spec["square_length_m"]),
        float(spec["marker_length_m"]),
        aruco_dict,
    )
    if hasattr(board, "setLegacyPattern"):
        board.setLegacyPattern(bool(spec.get("legacy", False)))
    det_params = cv2.aruco.DetectorParameters()
    det_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det_params.minMarkerPerimeterRate = 0.015
    detector = cv2.aruco.CharucoDetector(board, detectorParams=det_params)
    return board, detector


def detect_board(bgr: np.ndarray, board: Any, detector: Any, K: np.ndarray, dist: np.ndarray, min_corners: int) -> dict[str, Any]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    c_corners, c_ids, m_corners, m_ids = detector.detectBoard(gray)
    vis = bgr.copy()

    # Draw markers directly with polylines (immune to OpenCV 5.1.0 drawDetectedMarkers shape bugs)
    n_markers = 0
    if m_corners is not None and m_ids is not None:
        m_ids_flat = np.asarray(m_ids).reshape(-1)
        n_markers = int(min(len(m_corners), len(m_ids_flat)))
        for k in range(n_markers):
            poly = np.asarray(m_corners[k], dtype=np.float32).reshape(-1, 2)
            if len(poly) >= 4:
                pts_i = np.round(poly).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(vis, [pts_i], True, (255, 180, 0), 2, cv2.LINE_AA)
                c_pt = np.round(poly.mean(axis=0)).astype(int)
                cv2.putText(vis, str(int(m_ids_flat[k])), (int(c_pt[0]) - 8, int(c_pt[1]) + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 220, 80), 1, cv2.LINE_AA)

    # Extract ChArUco corners directly as (N, 2) + (N,) (immune to OpenCV 5.1.0 (N,2) vs (N,1,2) bug)
    img_pts = None
    ids_flat = None
    n_corners = 0
    if c_corners is not None and c_ids is not None:
        pts_arr = np.asarray(c_corners, dtype=np.float64).reshape(-1, 2)
        ids_arr = np.asarray(c_ids, dtype=np.int32).reshape(-1)
        if len(pts_arr) > 0 and len(pts_arr) == len(ids_arr):
            img_pts = pts_arr
            ids_flat = ids_arr
            n_corners = int(len(ids_flat))
            for (u, v), cid in zip(img_pts, ids_flat):
                ui, vi = int(round(u)), int(round(v))
                cv2.circle(vis, (ui, vi), 4, (0, 255, 0), -1)
                cv2.circle(vis, (ui, vi), 4, (0, 60, 0), 1)

    if img_pts is None or ids_flat is None or n_corners < min_corners:
        return {"ok": False, "reason": f"corners {n_corners}/{min_corners} (m={n_markers})", "n_corners": n_corners, "vis": vis}

    all_board_corners = np.asarray(board.getChessboardCorners(), dtype=np.float64).reshape(-1, 3)
    if int(ids_flat.max()) >= len(all_board_corners) or int(ids_flat.min()) < 0:
        return {"ok": False, "reason": "charuco id out of range", "n_corners": n_corners, "vis": vis}
    obj_pts = all_board_corners[ids_flat]

    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
        return {"ok": False, "reason": "solvePnP failed", "n_corners": n_corners, "vis": vis}

    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img_pts) ** 2, axis=1))))
    cv2.drawFrameAxes(vis, K, dist, rvec, tvec, 0.06, 2)
    return {
        "ok": True,
        "n_markers": n_markers,
        "n_corners": n_corners,
        "rvec": rvec.reshape(3).astype(float).tolist(),
        "tvec": tvec.reshape(3).astype(float).tolist(),
        "obj_pts_m": obj_pts.astype(float).tolist(),
        "img_pts_px": img_pts.astype(float).tolist(),
        "reproj_rms_px": rms,
        "dist_m": float(tvec.reshape(3)[2]),
        "vis": vis,
    }


class DualStreamClient:
    def __init__(self, host: str, head_meta: dict[str, Any], chest_meta: dict[str, Any]) -> None:
        self._lock = Lock()
        self.ctx = zmq.Context()
        self.sub_head = self.ctx.socket(zmq.SUB)
        self.sub_head.setsockopt(zmq.LINGER, 0)
        self.sub_head.setsockopt(zmq.SUBSCRIBE, b"")
        self.sub_head.setsockopt(zmq.CONFLATE, 1)
        self.sub_head.connect(f"tcp://{host}:{int(head_meta['zmq_port'])}")

        self.sub_chest = self.ctx.socket(zmq.SUB)
        self.sub_chest.setsockopt(zmq.LINGER, 0)
        self.sub_chest.setsockopt(zmq.SUBSCRIBE, b"")
        self.sub_chest.setsockopt(zmq.CONFLATE, 1)
        self.sub_chest.connect(f"tcp://{host}:{int(chest_meta['zmq_port'])}")
        time.sleep(0.15)

    def grab_pair(self, *, flush: bool = False) -> tuple[np.ndarray, bytes, float, np.ndarray, bytes, float]:
        with self._lock:
            if flush:
                for s in (self.sub_head, self.sub_chest):
                    try:
                        s.recv(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        pass
            if not self.sub_chest.poll(1500):
                raise TimeoutError("chest_camera RGB 超时")
            c_bytes = self.sub_chest.recv()
            c_ts = time.time()
            if not self.sub_head.poll(1500):
                raise TimeoutError("head_camera RGB 超时")
            h_bytes = self.sub_head.recv()
            h_ts = time.time()

        c_bgr = cv2.imdecode(np.frombuffer(c_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        h_bgr = cv2.imdecode(np.frombuffer(h_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if c_bgr is None or h_bgr is None:
            raise RuntimeError("JPEG 解码失败")
        return c_bgr, c_bytes, c_ts, h_bgr, h_bytes, h_ts

    def close(self) -> None:
        with self._lock:
            self.sub_head.close()
            self.sub_chest.close()
            self.ctx.term()


class DualCalibApp:
    def __init__(
        self,
        *,
        stream: DualStreamClient,
        head_meta: dict[str, Any],
        chest_meta: dict[str, Any],
        spec: dict[str, Any],
        out_dir: Path,
        dy_mm: float | None,
        dx_mm: float = 0.0,
        max_reproj_px: float = 2.5,
    ) -> None:
        self.stream = stream
        self.head_meta = head_meta
        self.chest_meta = chest_meta
        self.spec = spec
        self.out_dir = out_dir
        self.dy_mm = dy_mm
        self.dx_mm = dx_mm
        self.max_reproj_px = max_reproj_px

        hi, ci = head_meta["intrinsics"], chest_meta["intrinsics"]
        self.K_head = np.array([[hi["fx"], 0.0, hi["cx"]], [0.0, hi["fy"], hi["cy"]], [0.0, 0.0, 1.0]], dtype=np.float64)
        self.dist_head = np.asarray(hi.get("coeffs", [0, 0, 0, 0, 0]), dtype=np.float64)
        self.K_chest = np.array([[ci["fx"], 0.0, ci["cx"]], [0.0, ci["fy"], ci["cy"]], [0.0, 0.0, 1.0]], dtype=np.float64)
        self.dist_chest = np.asarray(ci.get("coeffs", [0, 0, 0, 0, 0]), dtype=np.float64)

        self.board, self.detector = build_board(spec)
        self.T_torso_head_opt, self.T_torso_d455 = load_urdf_head_and_d455()

        self.stop_event = Event()
        self._lock = Lock()
        self._det_lock = Lock()
        self.pairs: list[dict[str, Any]] = []
        self.latest_jpeg: bytes | None = None
        self.last_solution: dict[str, Any] | None = None
        self.flash_until = 0.0
        self._thread = Thread(target=self._preview_loop, name="dual-preview", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _annotate_pane(self, vis: np.ndarray, title: str, det: dict[str, Any]) -> np.ndarray:
        h, w = vis.shape[:2]
        ok = det["ok"] and det["reproj_rms_px"] <= self.max_reproj_px
        color = (25, 115, 35) if ok else ((15, 95, 165) if det["ok"] else (20, 20, 130))
        txt = (
            f"{title} | READY c={det['n_corners']} PnP={det['reproj_rms_px']:.2f}px Z={det['dist_m']:.2f}m"
            if ok
            else f"{title} | {det.get('reason', 'HIGH_PNP')}"
        )
        cv2.rectangle(vis, (0, 0), (w, 30), color, -1)
        cv2.putText(vis, txt, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        return vis

    def _preview_loop(self) -> None:
        while not self.stop_event.is_set():
            t0 = time.monotonic()
            try:
                c_bgr, _, _, h_bgr, _, _ = self.stream.grab_pair(flush=False)
                with self._det_lock:
                    c_det = detect_board(c_bgr, self.board, self.detector, self.K_chest, self.dist_chest, self.spec["min_corners"])
                    h_det = detect_board(h_bgr, self.board, self.detector, self.K_head, self.dist_head, self.spec["min_corners"])
                left = self._annotate_pane(c_det["vis"], "CHEST (TOP :55558)", c_det)
                right = self._annotate_pane(h_det["vis"], "HEAD (BOT :55555)", h_det)
                combo = np.hstack([left, right])
                # Resize slightly for super crisp fast LAN viewing (1080x405)
                combo = cv2.resize(combo, (1080, 405), interpolation=cv2.INTER_AREA)
                if time.monotonic() < self.flash_until:
                    cv2.rectangle(combo, (2, 2), (combo.shape[1] - 3, combo.shape[0] - 3), (0, 255, 120), 4)
                ok, enc = cv2.imencode(".jpg", combo, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                if ok:
                    with self._lock:
                        self.latest_jpeg = enc.tobytes()
            except Exception as exc:
                print(f"[preview警告] {exc}", file=sys.stderr, flush=True)
                time.sleep(0.15)
                continue
            dt = time.monotonic() - t0
            if dt < 0.06:
                time.sleep(0.06 - dt)

    def _save_session(self) -> None:
        payload = {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "head_meta": self.head_meta,
            "chest_meta": self.chest_meta,
            "board_spec": self.spec,
            "dy_mm": self.dy_mm,
            "dx_mm": self.dx_mm,
            "pairs": self.pairs,
        }
        (self.out_dir / "dual_session.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    def capture_pair(self) -> tuple[bool, str]:
        try:
            c_bgr, c_bytes, c_ts, h_bgr, h_bytes, h_ts = self.stream.grab_pair(flush=True)
            with self._det_lock:
                c_det = detect_board(c_bgr, self.board, self.detector, self.K_chest, self.dist_chest, self.spec["min_corners"])
                h_det = detect_board(h_bgr, self.board, self.detector, self.K_head, self.dist_head, self.spec["min_corners"])
        except Exception as exc:
            return False, f"采集失败：{exc}"

        if not c_det["ok"]:
            return False, f"胸口相机未检出上板：{c_det['reason']}"
        if not h_det["ok"]:
            return False, f"头部相机未检出下板：{h_det['reason']}"
        if c_det["reproj_rms_px"] > self.max_reproj_px or h_det["reproj_rms_px"] > self.max_reproj_px:
            return False, f"PnP 重投影过大 (chest={c_det['reproj_rms_px']:.2f}px, head={h_det['reproj_rms_px']:.2f}px)"

        gap_ms = abs(c_ts - h_ts) * 1000.0
        with self._lock:
            pid = len(self.pairs) + 1
        (self.out_dir / f"pair_{pid:02d}_chest.jpg").write_bytes(c_bytes)
        (self.out_dir / f"pair_{pid:02d}_head.jpg").write_bytes(h_bytes)
        cv2.imwrite(str(self.out_dir / f"pair_{pid:02d}_vis.jpg"), np.hstack([c_det["vis"], h_det["vis"]]))

        pair = {
            "pair_id": pid,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "cam_gap_ms": round(gap_ms, 2),
            "chest": {k: v for k, v in c_det.items() if k != "vis"},
            "head": {k: v for k, v in h_det.items() if k != "vis"},
        }
        with self._lock:
            self.pairs.append(pair)
            self.flash_until = time.monotonic() + 0.35
            self._save_session()
            cnt = len(self.pairs)
        return True, (
            f"已保存第 {cnt} 组！chest(上板) c={c_det['n_corners']} Z={c_det['dist_m']:.2f}m | "
            f"head(下板) c={h_det['n_corners']} Z={h_det['dist_m']:.2f}m | 时差 {gap_ms:.1f}ms"
        )

    def undo(self) -> tuple[bool, str]:
        with self._lock:
            if not self.pairs:
                return False, "没有可撤销的样本"
            last = self.pairs.pop()
            self._save_session()
            cnt = len(self.pairs)
        return True, f"已撤销第 {last['pair_id']} 组，剩余 {cnt} 组"

    def solve(self, dy_mm: float | None = None, dx_mm: float | None = None) -> tuple[bool, dict[str, Any]]:
        if dy_mm is not None:
            self.dy_mm = float(dy_mm)
        if dx_mm is not None:
            self.dx_mm = float(dx_mm)
        if self.dy_mm is None or self.dy_mm <= 50.0:
            return False, {"error": "请先填写有效的两板上下间距 dy (mm)（上板黑格顶边到下板黑格顶边，通常 400–1000 mm）"}

        with self._lock:
            pairs = list(self.pairs)
            self._save_session()
        if not pairs:
            return False, {"error": "请先至少采集 1 组双相机画面（建议 3–6 组）"}

        try:
            res = solve_dual_camera_core(
                pairs,
                self.K_head, self.dist_head,
                self.K_chest, self.dist_chest,
                dy_up_m=self.dy_mm / 1000.0,
                dx_right_m=self.dx_mm / 1000.0,
            )
        except Exception as exc:
            return False, {"error": str(exc)}

        T_hc = res["T_head_from_chest_optical"]
        T_torso_chest_opt = self.T_torso_head_opt @ T_hc
        T_torso_chest_link = make_T(T_torso_chest_opt[:3, :3] @ R_LINK_FROM_OPTICAL.T, T_torso_chest_opt[:3, 3])
        link_xyz = T_torso_chest_link[:3, 3].tolist()
        link_rpy_rad = list(rot_to_rpy_xyz(T_torso_chest_link[:3, :3]))
        link_rpy_deg = [math.degrees(v) for v in link_rpy_rad]

        output = {
            "calibrated_at": datetime.now(timezone.utc).isoformat(),
            "method": "dual_camera_whiteboard_via_head",
            "session_dir": str(self.out_dir),
            "camera_key": "chest_camera",
            "camera_serial": self.chest_meta.get("serial_number"),
            "parent_frame": "torso_link",
            "optical_rpy_rad": list(OPTICAL_RPY_RAD),
            "torso_to_chest_link": {
                "xyz_m": [round(v, 6) for v in link_xyz],
                "rpy_rad": [round(v, 6) for v in link_rpy_rad],
                "rpy_deg": [round(v, 3) for v in link_rpy_deg],
            },
            "T_torso_from_optical": T_torso_chest_opt.tolist(),
            "T_head_from_chest_optical": T_hc.tolist(),
            "intrinsics": self.chest_meta["intrinsics"],
            "metrics": res["metrics"],
            "per_frame": res["per_frame"],
        }
        out_path = self.out_dir / "chest_extrinsics.json"
        out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        with self._lock:
            self.last_solution = output
        print_summary(output, out_path, self.T_torso_d455)
        return True, output

    def ui_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "num_pairs": len(self.pairs),
                "dy_mm": self.dy_mm,
                "dx_mm": self.dx_mm,
                "pairs": [
                    {
                        "id": p["pair_id"],
                        "c_corners": p["chest"]["n_corners"],
                        "c_dist": round(p["chest"]["dist_m"], 2),
                        "h_corners": p["head"]["n_corners"],
                        "h_dist": round(p["head"]["dist_m"], 2),
                    }
                    for p in self.pairs
                ],
                "solution": None if self.last_solution is None else {
                    "torso_to_chest_link": self.last_solution["torso_to_chest_link"],
                    "metrics": self.last_solution["metrics"],
                    "per_frame": self.last_solution["per_frame"],
                    "saved_path": str(self.out_dir / "chest_extrinsics.json"),
                },
            }


def print_summary(output: dict[str, Any], out_path: Path, T_d455: np.ndarray | None) -> None:
    l = output["torso_to_chest_link"]
    m = output["metrics"]
    print("\n================ 方案1 双相机白板标定结果 ================")
    print(f"组数：{m['num_pairs']} | dy={m['dy_up_mm']} mm, dx={m['dx_right_mm']} mm")
    print(f"torso_link -> chest_link:")
    print(f"  xyz (m)   = {l['xyz_m']}")
    print(f"  rpy (deg) = {l['rpy_deg']}  (pitch 负值=向上仰)")
    if T_d455 is not None:
        d_xyz = [round(v, 5) for v in T_d455[:3, 3].tolist()]
        d_rpy = [round(math.degrees(v), 2) for v in rot_to_rpy_xyz(T_d455[:3, :3])]
        print(f"对照 URDF d455_link: xyz={d_xyz}, rpy={d_rpy}")
    print(f"重投影 RMS：chest={m['chest_reproj_rms_px']} px, head={m['head_reproj_rms_px']} px")
    print(f"帧间一致性：最大位置差 {m['inter_frame_pos_max_diff_mm']} mm | 最大角度差 {m['inter_frame_rot_max_diff_deg']} deg")
    print(f"上下板平行度检验：法向最大偏差 {m['max_board_parallel_diff_deg']} deg（应 < 2°）")
    print(f"已保存：{out_path}")
    print("==========================================================\n", flush=True)


WEB_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>G1 双相机白板标定 (chest + head)</title>
<style>
  body { background:#0f172a; color:#f1f5f9; font-family:system-ui,sans-serif; margin:14px; text-align:center; }
  img { border:2px solid #475569; border-radius:8px; max-width:98vw; height:auto; background:#000; }
  .box { max-width:1080px; margin:12px auto; background:#1e293b; border-radius:8px; padding:14px; text-align:left; }
  .row { display:flex; gap:12px; align-items:center; flex-wrap:wrap; margin-bottom:10px; }
  label { font-size:14px; color:#e2e8f0; }
  input { width:95px; padding:6px 8px; border-radius:5px; border:1px solid #64748b; background:#0f172a; color:#fff; font-size:14px; }
  button { font-size:15px; padding:9px 18px; border:none; border-radius:6px; cursor:pointer; font-weight:600; color:#fff; }
  .cap { background:#16a34a; }
  .und { background:#d97706; }
  .sol { background:#9333ea; }
  #msg { padding:8px 10px; background:#0f172a; border-radius:6px; font-family:monospace; color:#86efac; margin-bottom:8px; }
  pre { background:#0f172a; padding:10px; border-radius:6px; font-size:12px; color:#bae6fd; white-space:pre-wrap; margin:8px 0 0 0; }
</style>
</head>
<body>
  <h3 style="margin:0 0 8px 0;">G1 胸口相机标定（方案1：白板上下双标定板 · 借头相机传递 · 零掰臂）</h3>
  <img id="view" width="1080" height="405" />
  <div id="fps" style="font-size:12px;color:#94a3b8;margin-top:4px;">连接中...</div>
  <div class="box">
    <div id="msg">两张标定板上下贴平在白板上 → 左右两画面同时变绿 READY → 采 3~6 组（可微调白板角度）→ 填好上下间距点「一键求解」</div>
    <div class="row">
      <button class="cap" onclick="post('/capture')">1. 采集双帧 (Space)</button>
      <button class="und" onclick="post('/undo')">撤销上一组 (U)</button>
      <label>上下间距 dy (mm): <input id="dy" type="number" step="0.5" placeholder="例如 600" /></label>
      <label style="font-size:12px;color:#94a3b8;">(= 两板黑格之间白缝 + 180)</label>
      <label>左右错位 dx (mm): <input id="dx" type="number" step="0.5" value="0" /></label>
      <button class="sol" onclick="solveNow()">2. 一键求解外参</button>
    </div>
    <div id="pairs" style="font-family:monospace;font-size:13px;color:#cbd5e1;"></div>
    <pre id="sol" style="display:none;"></pre>
  </div>
<script>
const img = document.getElementById('view');
const fpsEl = document.getElementById('fps');
const msgEl = document.getElementById('msg');
let frames = 0, lastT = performance.now(), busy = false;
async function pull() {
  if (busy) return;
  busy = true;
  try {
    const r = await fetch('/frame.jpg?t=' + Date.now(), {cache:'no-store'});
    if (r.ok) {
      const b = await r.blob();
      const u = URL.createObjectURL(b);
      const old = img.src;
      img.onload = () => {
        if (old && old.startsWith('blob:')) URL.revokeObjectURL(old);
        frames++; const now = performance.now();
        if (now - lastT >= 1000) {
          fpsEl.textContent = '双路同步预览 ' + (frames * 1000 / (now - lastT)).toFixed(1) + ' fps';
          frames = 0; lastT = now;
        }
        busy = false; setTimeout(pull, 20);
      };
      img.onerror = () => { busy = false; setTimeout(pull, 200); };
      img.src = u; return;
    }
  } catch (e) {}
  busy = false; setTimeout(pull, 250);
}
pull();

async function post(url, body={}) {
  const r = await fetch(url, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
  const d = await r.json();
  msgEl.textContent = d.message || (d.ok ? 'OK' : '失败');
  msgEl.style.color = d.ok ? '#86efac' : '#fca5a5';
  await refresh();
}
function solveNow() {
  const dy = parseFloat(document.getElementById('dy').value);
  const dx = parseFloat(document.getElementById('dx').value || '0');
  post('/solve', {dy_mm: isNaN(dy) ? null : dy, dx_mm: isNaN(dx) ? 0 : dx});
}
async function refresh() {
  const s = await (await fetch('/state', {cache:'no-store'})).json();
  if (s.dy_mm !== null && !document.getElementById('dy').value) document.getElementById('dy').value = s.dy_mm;
  document.getElementById('pairs').textContent = `已采集 ${s.num_pairs} 组：` + s.pairs.map(p => `#${p.id}(C:${p.c_corners}c/${p.c_dist}m, H:${p.h_corners}c/${p.h_dist}m)`).join('  ');
  const el = document.getElementById('sol');
  if (s.solution) {
    const l = s.solution.torso_to_chest_link, m = s.solution.metrics;
    let t = `已保存: ${s.solution.saved_path}\ntorso -> chest_link:\n  xyz (m)   = [${l.xyz_m.join(', ')}]\n  rpy (deg) = [${l.rpy_deg.join(', ')}]  (pitch负=向上仰)\n`;
    t += `重投影 RMS: chest=${m.chest_reproj_rms_px}px, head=${m.head_reproj_rms_px}px | 帧间最大差: ${m.inter_frame_pos_max_diff_mm}mm / ${m.inter_frame_rot_max_diff_deg}° | 上下板平行偏差: ${m.max_board_parallel_diff_deg}°`;
    el.textContent = t; el.style.display = 'block';
  }
}
refresh();
document.addEventListener('keydown', (e) => {
  if (document.activeElement.tagName === 'INPUT') return;
  if (e.code === 'Space' || e.code === 'Enter') { e.preventDefault(); post('/capture'); }
  else if (e.key === 'u' || e.key === 'U') { post('/undo'); }
});
</script>
</body>
</html>
"""


def start_web_server(app: DualCalibApp, port: int) -> ThreadingHTTPServer:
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

        def _json(self, obj: dict[str, Any]) -> None:
            b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                b = WEB_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
                return
            if path == "/frame.jpg":
                with app._lock:
                    jpg = app.latest_jpeg
                if jpg is None:
                    self.send_response(503); self.send_header("Content-Length", "0"); self.end_headers(); return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(jpg)
                return
            if path == "/state":
                self._json(app.ui_state())
                return
            self.send_error(404)

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            n = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
            if path == "/capture":
                ok, msg = app.capture_pair()
                print(f"  {msg}", flush=True)
                self._json({"ok": ok, "message": msg})
            elif path == "/undo":
                ok, msg = app.undo()
                print(f"  {msg}", flush=True)
                self._json({"ok": ok, "message": msg})
            elif path == "/solve":
                ok, res = app.solve(data.get("dy_mm"), data.get("dx_mm"))
                msg = (
                    f"求解成功！chest={res['metrics']['chest_reproj_rms_px']}px, head={res['metrics']['head_reproj_rms_px']}px, 平行差={res['metrics']['max_board_parallel_diff_deg']}°"
                    if ok else f"求解失败：{res.get('error')}"
                )
                self._json({"ok": ok, "message": msg})
            else:
                self.send_error(404)

    class ReuseServer(ThreadingHTTPServer):
        allow_reuse_address = True

    srv = ReuseServer(("0.0.0.0", port), Handler)
    Thread(target=srv.serve_forever, name="dual-web", daemon=True).start()
    return srv


def run_self_test() -> int:
    K_h = np.array([[608.53, 0.0, 324.36], [0.0, 608.37, 239.55], [0.0, 0.0, 1.0]])
    K_c = np.array([[604.14, 0.0, 324.60], [0.0, 603.15, 248.40], [0.0, 0.0, 1.0]])
    dist = np.zeros(5)

    R_h_link = Rotation.from_euler("xyz", [0.0, 0.8307767, 0.0]).as_matrix()
    T_th = make_T(R_h_link @ R_LINK_FROM_OPTICAL, np.array([0.0576235, 0.01753, 0.42987]))
    R_c_link = Rotation.from_euler("xyz", [0.015, math.radians(-25.0), -0.01]).as_matrix()
    T_tc_true = make_T(R_c_link @ R_LINK_FROM_OPTICAL, np.array([0.095, 0.025, 0.295]))

    dy_up_m, dx_right_m = 0.65, 0.01
    T_bot_from_top = T_bot_from_top_matrix(dy_up_m, dx_right_m)
    obj = np.array([[(c + 1) * 0.036, (r + 1) * 0.036, 0.0] for r in range(4) for c in range(4)])

    for label, noise_px, max_pos_mm, max_rot_deg in [
        ("NOISELESS", 0.0, 0.01, 0.001),
        ("NOISY_0.3PX", 0.3, 5.0, 0.35),
    ]:
        rng = np.random.default_rng(123)
        frames = []
        for k in range(6):
            R_wb = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]) @ Rotation.from_euler(
                "xyz", rng.uniform([-0.25, -0.30, -0.10], [0.25, 0.30, 0.10])
            ).as_matrix()
            t_bot = np.array([0.78 + rng.uniform(-0.10, 0.10), 0.09 + rng.uniform(-0.06, 0.06), -0.02])
            T_torso_bot = make_T(R_wb, t_bot)
            T_hb = inv_T(T_th) @ T_torso_bot
            T_ct = inv_T(T_tc_true) @ T_torso_bot @ T_bot_from_top

            pts_h = (T_hb[:3, :3] @ obj.T).T + T_hb[:3, 3]
            img_h = project_pts(pts_h, K_h, dist) + (rng.normal(0.0, noise_px, size=(len(obj), 2)) if noise_px > 0 else 0.0)
            ok1, rv_h, tv_h = cv2.solvePnP(obj, img_h, K_h, dist)

            pts_c = (T_ct[:3, :3] @ obj.T).T + T_ct[:3, 3]
            img_c = project_pts(pts_c, K_c, dist) + (rng.normal(0.0, noise_px, size=(len(obj), 2)) if noise_px > 0 else 0.0)
            ok2, rv_c, tv_c = cv2.solvePnP(obj, img_c, K_c, dist)
            assert ok1 and ok2
            frames.append({
                "pair_id": k + 1,
                "head": {"rvec": rv_h.ravel().tolist(), "tvec": tv_h.ravel().tolist(), "obj_pts_m": obj.tolist(), "img_pts_px": img_h.tolist()},
                "chest": {"rvec": rv_c.ravel().tolist(), "tvec": tv_c.ravel().tolist(), "obj_pts_m": obj.tolist(), "img_pts_px": img_c.tolist()},
            })

        res = solve_dual_camera_core(frames, K_h, dist, K_c, dist, dy_up_m, dx_right_m)
        T_tc_est = T_th @ res["T_head_from_chest_optical"]
        pos_err_mm = float(np.linalg.norm(T_tc_est[:3, 3] - T_tc_true[:3, 3]) * 1000.0)
        rot_err_deg = float(np.degrees(Rotation.from_matrix(T_tc_est[:3, :3].T @ T_tc_true[:3, :3]).magnitude()))
        print(
            f"[SELF-TEST {label}] head={res['metrics']['head_reproj_rms_px']}px chest={res['metrics']['chest_reproj_rms_px']}px | "
            f"cam_pos_err={pos_err_mm:.4f} mm, cam_rot_err={rot_err_deg:.4f} deg"
        )
        assert pos_err_mm < max_pos_mm and rot_err_deg < max_rot_deg
    return 0


def solve_offline(session_dir: Path, dy_mm: float | None, dx_mm: float | None) -> int:
    data = json.loads((session_dir / "dual_session.json").read_text(encoding="utf-8"))
    dy = dy_mm if dy_mm is not None else data.get("dy_mm")
    dx = dx_mm if dx_mm is not None else data.get("dx_mm", 0.0)
    if dy is None:
        raise SystemExit("请通过 --dy-mm 指定两板上下间距（mm）")
    hi, ci = data["head_meta"]["intrinsics"], data["chest_meta"]["intrinsics"]
    K_h = np.array([[hi["fx"], 0.0, hi["cx"]], [0.0, hi["fy"], hi["cy"]], [0.0, 0.0, 1.0]], dtype=np.float64)
    d_h = np.asarray(hi.get("coeffs", [0, 0, 0, 0, 0]), dtype=np.float64)
    K_c = np.array([[ci["fx"], 0.0, ci["cx"]], [0.0, ci["fy"], ci["cy"]], [0.0, 0.0, 1.0]], dtype=np.float64)
    d_c = np.asarray(ci.get("coeffs", [0, 0, 0, 0, 0]), dtype=np.float64)
    res = solve_dual_camera_core(data["pairs"], K_h, d_h, K_c, d_c, dy / 1000.0, dx / 1000.0)
    T_th, T_d455 = load_urdf_head_and_d455()
    T_tc = T_th @ res["T_head_from_chest_optical"]
    T_link = make_T(T_tc[:3, :3] @ R_LINK_FROM_OPTICAL.T, T_tc[:3, 3])
    rpy_rad = list(rot_to_rpy_xyz(T_link[:3, :3]))
    output = {
        "calibrated_at": datetime.now(timezone.utc).isoformat(),
        "method": "dual_camera_whiteboard_via_head",
        "session_dir": str(session_dir),
        "camera_key": "chest_camera",
        "camera_serial": data["chest_meta"].get("serial_number"),
        "parent_frame": "torso_link",
        "optical_rpy_rad": list(OPTICAL_RPY_RAD),
        "torso_to_chest_link": {
            "xyz_m": [round(v, 6) for v in T_link[:3, 3].tolist()],
            "rpy_rad": [round(v, 6) for v in rpy_rad],
            "rpy_deg": [round(math.degrees(v), 3) for v in rpy_rad],
        },
        "T_torso_from_optical": T_tc.tolist(),
        "T_head_from_chest_optical": res["T_head_from_chest_optical"].tolist(),
        "intrinsics": ci,
        "metrics": res["metrics"],
        "per_frame": res["per_frame"],
    }
    out_path = session_dir / "chest_extrinsics.json"
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print_summary(output, out_path, T_d455)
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
    parser.add_argument("--board", choices=sorted(BOARD_PRESETS), default="whiteboard",
                        help="标定板规格：默认 whiteboard (5x5, 36mm/27mm, 180x180mm)")
    parser.add_argument("--dy-mm", type=float, help="上板黑格顶边到下板黑格顶边的竖直间距 (mm)")
    parser.add_argument("--dx-mm", type=float, default=0.0, help="上板相对下板的向右错位 (mm，对齐时为 0)")
    parser.add_argument("--camera-host", default="192.168.123.164")
    parser.add_argument("--meta-port", type=int, default=60000)
    parser.add_argument("--web-port", type=int, default=8099)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--solve", type=Path, help="对已有会话目录离线重解")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()
    if args.solve is not None:
        return solve_offline(args.solve.resolve(), args.dy_mm, args.dx_mm)

    out_dir = args.output_dir or (
        Path.cwd() / "sessions" / f"dual-calib-{datetime.now().strftime('%Y%m%dT%H%M%S')}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = dict(BOARD_PRESETS[args.board])

    print(f"[1/2] 连接 PC2 {args.camera_host}:{args.meta_port} (head_camera + chest_camera) ...")
    head_meta, chest_meta = fetch_all_camera_meta(args.camera_host, args.meta_port)
    print(f"      OK: head=:{head_meta['zmq_port']} chest=:{chest_meta['zmq_port']} | board={args.board} ({spec['squares_x']}x{spec['squares_y']} {spec['square_length_m']*1000:.0f}mm)")

    stream = DualStreamClient(args.camera_host, head_meta, chest_meta)
    app = DualCalibApp(
        stream=stream, head_meta=head_meta, chest_meta=chest_meta, spec=spec,
        out_dir=out_dir, dy_mm=args.dy_mm, dx_mm=args.dx_mm,
    )
    srv = None
    try:
        app.start()
        srv = start_web_server(app, args.web_port)
        ip = local_ip_hint()
        print(f"[2/2] 会话目录：{out_dir}")
        print(f"\n>>> 请打开浏览器查看双相机同步画面与一键求解：")
        print(f"    http://{ip}:{args.web_port}\n")
        print("终端快捷键：直接回车采集双帧 / u撤销 / q退出\n")

        while not app.stop_event.is_set():
            try:
                cmd = input("[终端] 回车采集双帧 / u撤销 / q退出 > ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                break
            if cmd in ("q", "quit", "exit"):
                break
            elif cmd == "":
                _, msg = app.capture_pair()
                print(f"  {msg}")
            elif cmd in ("u", "undo"):
                _, msg = app.undo()
                print(f"  {msg}")
    finally:
        app.stop_event.set()
        if app._thread.is_alive():
            app._thread.join(timeout=1.5)
        if srv is not None:
            srv.shutdown()
            srv.server_close()
        stream.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
