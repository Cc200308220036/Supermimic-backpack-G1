#!/usr/bin/env python3
"""Read-only interactive data collector with LIVE camera preview for Unitree G1 chest_camera calibration.

Features:
  - Strictly READ-ONLY on robot state (rt/lowstate) and PC2 camera ZMQ (chest_camera).
  - Real-time live preview showing detected ChArUco markers/corners, 3D axes, 3x3 FOV coverage grid,
    previously captured sample dots, and green/yellow/red capture readiness HUD.
  - Dual preview support:
      1) Native Tkinter window automatically opens when DISPLAY is available (Space/Enter to capture).
      2) Built-in lightweight Web MJPEG preview at http://<thor-ip>:8099 (works from any browser on LAN,
         even over plain SSH without X11, with clickable Capture/Undo buttons).
      3) Terminal keyboard commands (Enter / c / u / s / q) always work simultaneously.

Run on Thor with:
  ~/src/agent-harness/.pixi/envs/backpack/bin/python collect_chest_calib.py --board page2
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import sys
from threading import Event, Lock, Thread
import time
from typing import Any

import cv2
import numpy as np
import zmq

HARNESS_ROOT = Path.home() / "src" / "agent-harness"
for _mod in ("hpr-bp-g1", "hpr-bp-g1-bridge"):
    _p = str(HARNESS_ROOT / "modules" / _mod / "src")
    if _p not in sys.path:
        sys.path.insert(0, _p)

BOARD_PRESETS: dict[str, dict[str, Any]] = {
    "page1": {
        "squares_x": 5,
        "squares_y": 5,
        "square_length_m": 0.020,
        "marker_length_m": 0.015,
        "dict_name": "DICT_4X4_50",
        "legacy": False,
        "min_corners": 8,
    },
    "page2": {
        "squares_x": 4,
        "squares_y": 4,
        "square_length_m": 0.018,
        "marker_length_m": 0.0135,
        "dict_name": "DICT_4X4_50",
        "legacy": False,
        "min_corners": 5,
    },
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
    if not isinstance(cam, dict):
        raise RuntimeError(f"PC2 GET_DATA 中缺少 '{camera_key}' 字段，可用键：{list(raw.keys())}")
    if cam.get("status") != "ready":
        raise RuntimeError(f"{camera_key} 未就绪: status={cam.get('status')}, error={cam.get('error')}")
    if not cam.get("enable_zmq"):
        raise RuntimeError(f"{camera_key} 未开启 RGB ZMQ 流")
    return cam


class ChestStreamClient:
    """Latest-frame ZMQ SUB receiver for chest_rgb and optional chest_depth."""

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

    def grab(
        self, *, flush: bool = False, include_depth: bool = True
    ) -> tuple[np.ndarray, bytes, float, np.ndarray | None, float | None]:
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
                raise TimeoutError(f"等待 RGB 帧超时 (tcp://{self.host}:{self.meta['zmq_port']})")
            rgb_bytes = self.sub_rgb.recv()
            rgb_ts = time.time()
            bgr = cv2.imdecode(np.frombuffer(rgb_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError("RGB JPEG 解码失败")

            depth_u16 = None
            depth_ts = None
            if include_depth and self.sub_depth is not None and self.sub_depth.poll(200):
                d_bytes = self.sub_depth.recv()
                depth_ts = time.time()
                h, w = int(self.meta["depth_shape"][0]), int(self.meta["depth_shape"][1])
                if len(d_bytes) == h * w * 2:
                    depth_u16 = np.frombuffer(d_bytes, dtype="<u2").reshape(h, w).copy()
            return bgr, rgb_bytes, rgb_ts, depth_u16, depth_ts

    def close(self) -> None:
        with self._lock:
            self.sub_rgb.close()
            if self.sub_depth is not None:
                self.sub_depth.close()
            self.ctx.term()


class LowStateReader:
    """Thread-safe read-only holder for G1 rt/lowstate."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._sample: dict[str, Any] | None = None

    def update(self, msg: Any) -> None:
        now = time.time()
        q = [float(msg.motor_state[i].q) for i in range(29)]
        dq = [float(msg.motor_state[i].dq) for i in range(29)]
        quat = [float(v) for v in msg.imu_state.quaternion]
        sample = {
            "received_ts": now,
            "received_iso": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
            "tick": int(msg.tick),
            "q": q,
            "dq": dq,
            "quaternion_wxyz": quat,
        }
        with self._lock:
            self._sample = sample

    def read(self) -> dict[str, Any]:
        with self._lock:
            if self._sample is None:
                raise TimeoutError("尚未收到 rt/lowstate 反馈")
            return dict(self._sample)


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
    det_params.minMarkerPerimeterRate = 0.02
    detector = cv2.aruco.CharucoDetector(board, detectorParams=det_params)
    return board, detector


def detect_charuco_pose(
    bgr: np.ndarray,
    board: Any,
    detector: Any,
    K: np.ndarray,
    dist: np.ndarray,
    min_corners: int,
) -> dict[str, Any]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    c_corners, c_ids, m_corners, m_ids = detector.detectBoard(gray)
    n_markers = 0 if m_ids is None else int(len(m_ids))
    n_corners = 0 if c_ids is None else int(len(c_ids))

    vis = bgr.copy()
    n_markers = 0
    if m_corners is not None and m_ids is not None:
        m_ids_flat = np.asarray(m_ids).reshape(-1)
        n_markers = int(min(len(m_corners), len(m_ids_flat)))
        for k in range(n_markers):
            poly = np.asarray(m_corners[k], dtype=np.float32).reshape(-1, 2)
            if len(poly) >= 4:
                pts_i = np.round(poly).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(vis, [pts_i], True, (255, 180, 0), 2, cv2.LINE_AA)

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
            for u, v in img_pts:
                cv2.circle(vis, (int(round(u)), int(round(v))), 4, (0, 255, 0), -1)

    if img_pts is None or ids_flat is None or n_corners < min_corners:
        return {
            "ok": False,
            "reason": f"ChArUco corners {n_corners}/{min_corners} (markers {n_markers})",
            "n_markers": n_markers,
            "n_corners": n_corners,
            "vis": vis,
        }

    all_board_corners = np.asarray(board.getChessboardCorners(), dtype=np.float64).reshape(-1, 3)
    obj_pts = all_board_corners[ids_flat]

    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
        return {
            "ok": False,
            "reason": "solvePnP failed",
            "n_markers": n_markers,
            "n_corners": n_corners,
            "vis": vis,
        }

    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
    errs = np.linalg.norm(proj.reshape(-1, 2) - img_pts, axis=1)
    reproj_rms = float(np.sqrt(np.mean(errs ** 2)))
    reproj_max = float(np.max(errs))

    cv2.drawFrameAxes(vis, K, dist, rvec, tvec, 0.03, 2)

    uv_mean = img_pts.mean(axis=0)
    board_center_obj = obj_pts.mean(axis=0, keepdims=True)
    R_cb, _ = cv2.Rodrigues(rvec)
    center_opt = (R_cb @ board_center_obj.T + tvec).ravel()

    return {
        "ok": True,
        "n_markers": n_markers,
        "n_corners": n_corners,
        "charuco_ids": ids_flat.astype(int).tolist(),
        "charuco_corners_px": img_pts.astype(float).tolist(),
        "rvec": rvec.reshape(3).astype(float).tolist(),
        "tvec": tvec.reshape(3).astype(float).tolist(),
        "center_opt_m": center_opt.astype(float).tolist(),
        "center_uv_px": uv_mean.astype(float).tolist(),
        "reproj_rms_px": reproj_rms,
        "reproj_max_px": reproj_max,
        "vis": vis,
    }


def sample_depth_at_board(
    depth_u16: np.ndarray | None,
    depth_scale: float,
    corners_px: list[list[float]],
) -> dict[str, Any] | None:
    if depth_u16 is None or not corners_px:
        return None
    h, w = depth_u16.shape
    pts = np.asarray(corners_px, dtype=np.float64)
    u_c, v_c = int(round(pts[:, 0].mean())), int(round(pts[:, 1].mean()))
    patch = depth_u16[max(0, v_c - 4) : min(h, v_c + 5), max(0, u_c - 4) : min(w, u_c + 5)]
    valid = patch[patch > 0].astype(np.float64) * depth_scale
    if valid.size == 0:
        return {"valid_count": 0, "center_depth_m": None}
    return {
        "valid_count": int(valid.size),
        "center_depth_m": float(np.median(valid)),
        "center_depth_std_m": float(np.std(valid)),
    }


def render_overlay(
    vis: np.ndarray,
    det: dict[str, Any],
    saved_uvs: list[tuple[float, float]],
    *,
    arm_speed: float,
    waist_speed: float,
    gap_ms: float,
    max_reproj_px: float,
    max_arm_speed: float,
    max_gap_ms: float,
    last_message: str,
    flash_active: bool,
) -> np.ndarray:
    h, w = vis.shape[:2]
    # Subtle 3x3 FOV coverage guide grid
    for frac in (1 / 3, 2 / 3):
        x = int(round(w * frac))
        y = int(round(h * frac))
        cv2.line(vis, (x, 34), (x, h - 28), (90, 90, 90), 1)
        cv2.line(vis, (0, y), (w, y), (90, 90, 90), 1)

    # Plot previously captured sample centers so user sees FOV coverage
    for idx, (su, sv) in enumerate(saved_uvs, start=1):
        pt = (int(round(su)), int(round(sv)))
        cv2.circle(vis, pt, 6, (255, 220, 0), -1)
        cv2.circle(vis, pt, 6, (20, 20, 20), 1)
        cv2.putText(vis, str(idx), (pt[0] + 7, pt[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 240, 120), 1, cv2.LINE_AA)

    # Readiness state
    if not det["ok"]:
        banner_color = (20, 20, 130)  # dark red
        status_txt = f"NO BOARD | N={len(saved_uvs):02d} | {det['reason']}"
    else:
        cz = det["center_opt_m"][2]
        reproj = det["reproj_rms_px"]
        moving = arm_speed > max_arm_speed or waist_speed > max_arm_speed
        stale = gap_ms > max_gap_ms
        bad_pnp = reproj > max_reproj_px
        if moving or stale or bad_pnp:
            banner_color = (15, 95, 165)  # amber/orange
            why = "MOVING" if moving else ("STALE" if stale else "HIGH_PNP")
            status_txt = (
                f"WAIT({why}) | N={len(saved_uvs):02d} | c={det['n_corners']} | "
                f"PnP={reproj:.2f}px | Z={cz:.2f}m | v={max(arm_speed, waist_speed):.2f}"
            )
        else:
            banner_color = (25, 115, 35)  # green
            status_txt = (
                f"READY | N={len(saved_uvs):02d} | c={det['n_corners']} | "
                f"PnP={reproj:.2f}px | Z={cz:.2f}m | v={max(arm_speed, waist_speed):.2f}"
            )

    cv2.rectangle(vis, (0, 0), (w, 32), banner_color, -1)
    cv2.putText(vis, status_txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.rectangle(vis, (0, h - 26), (w, h), (25, 25, 25), -1)
    footer = last_message or "SPACE/ENTER: Capture | U: Undo | Q: Quit"
    cv2.putText(vis, footer[:82], (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 220), 1, cv2.LINE_AA)

    if flash_active:
        cv2.rectangle(vis, (2, 2), (w - 3, h - 3), (0, 255, 120), 4)
    return vis


class CollectorApp:
    """Coordinates live camera preview, state checking, sample saving, web MJPEG, and Tkinter window."""

    def __init__(
        self,
        *,
        stream: ChestStreamClient,
        reader: LowStateReader,
        board: Any,
        detector: Any,
        K: np.ndarray,
        dist: np.ndarray,
        depth_scale: float,
        spec: dict[str, Any],
        out_dir: Path,
        max_reproj_px: float,
        max_arm_speed: float,
        max_gap_ms: float,
    ) -> None:
        self.stream = stream
        self.reader = reader
        self.board = board
        self.detector = detector
        self.K = K
        self.dist = dist
        self.depth_scale = depth_scale
        self.spec = spec
        self.out_dir = out_dir
        self.max_reproj_px = max_reproj_px
        self.max_arm_speed = max_arm_speed
        self.max_gap_ms = max_gap_ms

        self.stop_event = Event()
        self._lock = Lock()
        self._detect_lock = Lock()
        self.saved_samples: list[dict[str, Any]] = []
        self.next_idx = 1
        self.latest_vis_bgr: np.ndarray | None = None
        self.latest_vis_jpeg: bytes | None = None
        self.latest_status_text: str = "Starting camera..."
        self.last_message: str = ""
        self.flash_until: float = 0.0

        self._preview_thread = Thread(target=self._preview_loop, name="chest-preview", daemon=True)

    def start_preview_loop(self) -> None:
        self._preview_thread.start()

    def _preview_loop(self) -> None:
        while not self.stop_event.is_set():
            t0 = time.monotonic()
            try:
                bgr, _rgb_bytes, rgb_ts, _depth_u16, _depth_ts = self.stream.grab(flush=False, include_depth=False)
                lowstate = self.reader.read()
                gap_ms = abs(rgb_ts - lowstate["received_ts"]) * 1000.0
                arm_speed = float(np.max(np.abs(lowstate["dq"][22:29])))
                waist_speed = float(np.max(np.abs(lowstate["dq"][12:15])))
                with self._detect_lock:
                    det = detect_charuco_pose(bgr, self.board, self.detector, self.K, self.dist, self.spec["min_corners"])

                with self._lock:
                    saved_uvs = [tuple(s["detection"]["center_uv_px"]) for s in self.saved_samples]
                    last_msg = self.last_message
                    flash_active = time.monotonic() < self.flash_until

                vis = render_overlay(
                    det["vis"],
                    det,
                    saved_uvs,
                    arm_speed=arm_speed,
                    waist_speed=waist_speed,
                    gap_ms=gap_ms,
                    max_reproj_px=self.max_reproj_px,
                    max_arm_speed=self.max_arm_speed,
                    max_gap_ms=self.max_gap_ms,
                    last_message=last_msg,
                    flash_active=flash_active,
                )
                ok_enc, enc = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 68])
                status = (
                    f"N={len(saved_uvs)} | "
                    + (
                        f"OK c={det['n_corners']} PnP={det['reproj_rms_px']:.2f}px Z={det['center_opt_m'][2]:.3f}m"
                        if det["ok"]
                        else det["reason"]
                    )
                )
                with self._lock:
                    self.latest_vis_bgr = vis
                    if ok_enc:
                        self.latest_vis_jpeg = enc.tobytes()
                    self.latest_status_text = status
            except Exception as exc:
                with self._lock:
                    self.latest_status_text = f"Preview wait: {exc}"
                time.sleep(0.15)
                continue

            elapsed = time.monotonic() - t0
            if elapsed < 0.05:  # cap preview around ~20 fps
                time.sleep(0.05 - elapsed)

    def capture_sample(self, *, dry_run: bool = False) -> tuple[bool, str]:
        try:
            bgr, rgb_bytes, rgb_ts, depth_u16, depth_ts = self.stream.grab(flush=True, include_depth=not dry_run)
            lowstate = self.reader.read()
        except Exception as exc:
            msg = f"[失败] 读取相机或关节状态失败：{exc}"
            self._set_msg(msg)
            return False, msg

        gap_ms = abs(rgb_ts - lowstate["received_ts"]) * 1000.0
        arm_speed = float(np.max(np.abs(lowstate["dq"][22:29])))
        waist_speed = float(np.max(np.abs(lowstate["dq"][12:15])))
        try:
            with self._detect_lock:
                det = detect_charuco_pose(bgr, self.board, self.detector, self.K, self.dist, self.spec["min_corners"])
        except Exception as exc:
            msg = f"[失败] ChArUco 检测异常：{exc}"
            self._set_msg(msg)
            return False, msg

        if not det["ok"]:
            msg = f"[未通过] {det['reason']}（请调整位置或手腕朝向）"
            cv2.imwrite(str(self.out_dir / "last_debug.jpg"), det["vis"])
            self._set_msg(msg)
            return False, msg

        depth_info = sample_depth_at_board(depth_u16, self.depth_scale, det["charuco_corners_px"])
        cx, cy, cz = det["center_opt_m"]
        u, v = det["center_uv_px"]
        d_str = ""
        if depth_info and depth_info.get("center_depth_m") is not None:
            d_err_mm = (depth_info["center_depth_m"] - cz) * 1000.0
            d_str = f" | Depth={depth_info['center_depth_m']:.3f}m (d={d_err_mm:+.1f}mm)"

        if dry_run:
            msg = (
                f"[检查 OK] 角点 {det['n_corners']} | 码 {det['n_markers']} | "
                f"PnP {det['reproj_rms_px']:.2f}px | 距离 {cz:.3f}m{d_str} | "
                f"像素 ({u:.0f},{v:.0f}) | 臂速 {arm_speed:.3f}"
            )
            cv2.imwrite(str(self.out_dir / "last_debug.jpg"), det["vis"])
            self._set_msg(f"Check OK: c={det['n_corners']} Z={cz:.2f}m uv=({u:.0f},{v:.0f})")
            return True, msg

        if gap_ms > self.max_gap_ms:
            msg = f"[拒绝] 图像与 lowstate 时差 {gap_ms:.1f} ms > {self.max_gap_ms} ms，请重试"
            self._set_msg(msg)
            return False, msg
        if arm_speed > self.max_arm_speed or waist_speed > self.max_arm_speed:
            msg = f"[拒绝] 机械臂未静止（右臂 {arm_speed:.3f}, 腰部 {waist_speed:.3f} rad/s），扶稳 1 秒再采"
            self._set_msg("Rejected: arm moving, hold still 1s")
            return False, msg
        if det["reproj_rms_px"] > self.max_reproj_px:
            msg = f"[拒绝] PnP 重投影过大 ({det['reproj_rms_px']:.2f} px > {self.max_reproj_px} px)"
            self._set_msg(f"Rejected: high PnP {det['reproj_rms_px']:.2f}px")
            return False, msg

        with self._lock:
            stem = f"sample_{self.next_idx:03d}"
            self.next_idx += 1

        (self.out_dir / f"{stem}.jpg").write_bytes(rgb_bytes)
        cv2.imwrite(str(self.out_dir / f"{stem}_vis.jpg"), det["vis"])
        if depth_u16 is not None:
            np.save(self.out_dir / f"{stem}_depth.npy", depth_u16)

        det_save = {k: val for k, val in det.items() if k != "vis"}
        record = {
            "stem": stem,
            "rgb_ts": rgb_ts,
            "depth_ts": depth_ts,
            "rgb_lowstate_gap_ms": round(gap_ms, 2),
            "arm_max_speed_rad_s": round(arm_speed, 5),
            "waist_max_speed_rad_s": round(waist_speed, 5),
            "lowstate": lowstate,
            "detection": det_save,
            "depth_check": depth_info,
        }
        (self.out_dir / f"{stem}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
        with self._lock:
            self.saved_samples.append(record)
            count = len(self.saved_samples)
            self.flash_until = time.monotonic() + 0.35
            self.last_message = f"Saved {stem} (total {count}) | Z={cz:.2f}m PnP={det['reproj_rms_px']:.2f}px"

        msg = (
            f"[已保存 {stem} | 共 {count:02d} 组] 角点 {det['n_corners']} | "
            f"PnP {det['reproj_rms_px']:.2f}px | ({cx:+.3f}, {cy:+.3f}, {cz:.3f})m{d_str} | uv=({u:.0f},{v:.0f})"
        )
        return True, msg

    def undo_last(self) -> tuple[bool, str]:
        with self._lock:
            if not self.saved_samples:
                self.last_message = "Nothing to undo"
                return False, "当前没有可撤销的样本。"
            last = self.saved_samples.pop()
            count = len(self.saved_samples)
            self.last_message = f"Undid {last['stem']} (total {count})"
        stem = last["stem"]
        for suffix in (".json", ".jpg", "_vis.jpg", "_depth.npy"):
            p = self.out_dir / f"{stem}{suffix}"
            if p.exists():
                p.unlink()
        return True, f"已撤销 {stem}，剩余 {count} 组。"

    def status_summary(self) -> str:
        with self._lock:
            samples = list(self.saved_samples)
        if not samples:
            return "尚未采集任何样本。"
        pts = np.array([s["detection"]["center_opt_m"] for s in samples])
        uvs = np.array([s["detection"]["center_uv_px"] for s in samples])
        return (
            f"样本数：{len(samples)}\n"
            f"  相机系 3D 范围 X:[{pts[:,0].min():+.3f}, {pts[:,0].max():+.3f}] "
            f"Y:[{pts[:,1].min():+.3f}, {pts[:,1].max():+.3f}] "
            f"Z:[{pts[:,2].min():.3f}, {pts[:,2].max():.3f}] m\n"
            f"  像素范围 u:[{uvs[:,0].min():.0f}, {uvs[:,0].max():.0f}] "
            f"v:[{uvs[:,1].min():.0f}, {uvs[:,1].max():.0f}] (640x480)"
        )

    def _set_msg(self, msg: str) -> None:
        with self._lock:
            self.last_message = msg


WEB_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>G1 Chest Camera Calibration Live View</title>
<style>
  body { background:#111827; color:#f3f4f6; font-family:system-ui,sans-serif; text-align:center; margin:14px; }
  img { border:2px solid #374151; border-radius:8px; max-width:96vw; height:auto; background:#000; }
  .bar { margin:12px auto; display:flex; gap:12px; justify-content:center; flex-wrap:wrap; }
  button { font-size:16px; padding:10px 22px; border:none; border-radius:6px; cursor:pointer; font-weight:600; }
  .cap { background:#16a34a; color:#fff; }
  .chk { background:#2563eb; color:#fff; }
  .und { background:#d97706; color:#fff; }
  #msg { margin-top:10px; font-family:monospace; font-size:14px; color:#a7f3d0; min-height:22px; }
  #fps { margin-top:4px; font-family:monospace; font-size:12px; color:#9ca3af; }
</style>
</head>
<body>
  <h3>G1 chest_camera 实时预览与标定采集</h3>
  <img id="view" width="640" height="480" />
  <div id="fps">连接中...</div>
  <div class="bar">
    <button class="cap" onclick="act('/capture')">采集当前帧 (Space)</button>
    <button class="chk" onclick="act('/check')">检查视野</button>
    <button class="und" onclick="act('/undo')">撤销上一组 (U)</button>
  </div>
  <div id="msg">准备就绪：将标定板举到绿字 READY 状态后点击采集或按空格键</div>
<script>
const img = document.getElementById('view');
const fpsEl = document.getElementById('fps');
let frames = 0, lastT = performance.now(), busy = false;
async function pullNext() {
  if (busy) return;
  busy = true;
  try {
    const resp = await fetch('/frame.jpg?t=' + Date.now(), {cache: 'no-store'});
    if (resp.ok) {
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const old = img.src;
      img.onload = () => {
        if (old && old.startsWith('blob:')) URL.revokeObjectURL(old);
        frames++;
        const now = performance.now();
        if (now - lastT >= 1000) {
          fpsEl.textContent = '实时预览 ' + (frames * 1000 / (now - lastT)).toFixed(1) + ' fps (零缓冲延迟)';
          frames = 0; lastT = now;
        }
        busy = false;
        setTimeout(pullNext, 10);
      };
      img.onerror = () => { busy = false; setTimeout(pullNext, 200); };
      img.src = url;
      return;
    }
  } catch (e) {}
  busy = false;
  setTimeout(pullNext, 200);
}
pullNext();
async function act(url) {
  const r = await fetch(url, {method:'POST'});
  const d = await r.json();
  document.getElementById('msg').textContent = d.message;
  document.getElementById('msg').style.color = d.ok ? '#86efac' : '#fca5a5';
}
document.addEventListener('keydown', (e) => {
  if (e.code === 'Space' || e.code === 'Enter') { e.preventDefault(); act('/capture'); }
  else if (e.key === 'u' || e.key === 'U') { act('/undo'); }
});
</script>
</body>
</html>
"""


def start_web_preview(app: CollectorApp, port: int) -> ThreadingHTTPServer | None:
    if port <= 0:
        return None

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self) -> None:
            super().setup()
            try:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass

        def log_message(self, _format: str, *_args: Any) -> None:
            pass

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
                with app._lock:
                    jpg = app.latest_vis_jpeg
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
            if path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while not app.stop_event.is_set():
                        with app._lock:
                            jpg = app.latest_vis_jpeg
                        if jpg is not None:
                            self.wfile.write(
                                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                + str(len(jpg)).encode("ascii")
                                + b"\r\n\r\n"
                                + jpg
                                + b"\r\n"
                            )
                            self.wfile.flush()
                        time.sleep(0.06)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                return
            self.send_error(404)

        def do_POST(self) -> None:
            if self.path == "/capture":
                ok, msg = app.capture_sample(dry_run=False)
                print(f"\n  {msg}", flush=True)
            elif self.path == "/check":
                ok, msg = app.capture_sample(dry_run=True)
                print(f"\n  {msg}", flush=True)
            elif self.path == "/undo":
                ok, msg = app.undo_last()
                print(f"\n  {msg}", flush=True)
            else:
                self.send_error(404)
                return
            body = json.dumps({"ok": ok, "message": msg}, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class ReuseServer(ThreadingHTTPServer):
        allow_reuse_address = True

    try:
        server = ReuseServer(("0.0.0.0", port), Handler)
    except OSError as exc:
        print(f"[警告] Web 预览端口 {port} 启动失败（{exc}），将继续使用终端/窗口模式。", file=sys.stderr)
        return None
    Thread(target=server.serve_forever, name="chest-web-preview", daemon=True).start()
    return server


def local_ip_hint() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("192.168.123.164", 60000))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "192.168.123.88"


def run_terminal_loop(app: CollectorApp) -> None:
    while not app.stop_event.is_set():
        with app._lock:
            n = len(app.saved_samples)
        try:
            cmd = input(f"[已采 {n:02d} 组] 回车采集 / c检查 / u撤销 / s状态 / q结束 > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            app.stop_event.set()
            break
        if app.stop_event.is_set():
            break
        if cmd in ("q", "quit", "exit"):
            app.stop_event.set()
            break
        if cmd in ("u", "undo"):
            _, msg = app.undo_last()
            print(f"  {msg}")
        elif cmd in ("s", "status"):
            print(app.status_summary())
        elif cmd in ("c", "check"):
            _, msg = app.capture_sample(dry_run=True)
            print(f"  {msg}")
        elif cmd == "":
            _, msg = app.capture_sample(dry_run=False)
            print(f"  {msg}")
        else:
            print("  未知指令。按回车采集，或输入 c / u / s / q。")


def run_tk_window(app: CollectorApp) -> None:
    from tkinter import Label, TclError, Tk
    from PIL import Image, ImageTk

    try:
        root = Tk()
    except TclError as exc:
        print(f"[提示] 无法打开桌面窗口（{exc}），已回退到 Web 预览 + 终端模式。", file=sys.stderr)
        run_terminal_loop(app)
        return

    root.title("G1 chest_camera 标定实时预览 (Space/Enter采集, U撤销, Q退出)")
    label = Label(root)
    label.pack()

    def on_capture(_event=None):
        _, msg = app.capture_sample(dry_run=False)
        print(f"  {msg}", flush=True)

    def on_undo(_event=None):
        _, msg = app.undo_last()
        print(f"  {msg}", flush=True)

    def on_quit(_event=None):
        app.stop_event.set()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_quit)
    for key in ("<space>", "<Return>"):
        root.bind(key, on_capture)
    for key in ("u", "U"):
        root.bind(key, on_undo)
    for key in ("q", "Q", "<Escape>"):
        root.bind(key, on_quit)

    # Also allow terminal commands while Tk window is open
    Thread(target=run_terminal_loop, args=(app,), name="chest-stdin", daemon=True).start()

    photo_ref = [None]

    def tick():
        if app.stop_event.is_set():
            try:
                root.destroy()
            except TclError:
                pass
            return
        with app._lock:
            vis = None if app.latest_vis_bgr is None else app.latest_vis_bgr.copy()
        if vis is not None:
            rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
            photo_ref[0] = ImageTk.PhotoImage(Image.fromarray(rgb), master=root)
            label.configure(image=photo_ref[0])
        root.after(40, tick)

    root.after(40, tick)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        app.stop_event.set()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", choices=sorted(BOARD_PRESETS), default="page2",
                        help="标定板规格：page2=4x4 18mm/13.5mm（默认），page1=5x5 20mm/15mm")
    parser.add_argument("--camera-host", default="192.168.123.164")
    parser.add_argument("--meta-port", type=int, default=60000)
    parser.add_argument("--camera-key", default="chest_camera")
    parser.add_argument("--interface", default="enP2p1s0", help="G1 DDS 网卡名")
    parser.add_argument("--wrist-frame", default="right_wrist_yaw_link",
                        help="标定板固连的 URDF 连杆名（右手默认 right_wrist_yaw_link）")
    parser.add_argument("--max-reproj-px", type=float, default=2.0, help="单帧 PnP 重投影拒绝阈值（像素）")
    parser.add_argument("--max-arm-speed", type=float, default=0.06, help="采图时右臂最大关节角速度上限 (rad/s)")
    parser.add_argument("--max-gap-ms", type=float, default=120.0, help="图像与关节状态最大允许时间差 (ms)")
    parser.add_argument("--web-port", type=int, default=8099, help="浏览器实时预览端口（0 关闭，默认 8099）")
    parser.add_argument("--no-window", action="store_true", help="不弹出桌面 Tkinter 窗口（仅保留 Web 预览与终端）")
    parser.add_argument("--output-dir", type=Path, help="输出目录（默认在 sessions/ 下新建时间戳目录）")
    args = parser.parse_args()

    spec = dict(BOARD_PRESETS[args.board])
    out_dir = args.output_dir or (
        Path.cwd() / "sessions" / f"chest-calib-{datetime.now().strftime('%Y%m%dT%H%M%S')}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] 查询 PC2 {args.camera_host}:{args.meta_port} ({args.camera_key}) ...")
    cam_meta = fetch_camera_meta(args.camera_host, args.meta_port, args.camera_key)
    intr = cam_meta["intrinsics"]
    K = np.array(
        [[intr["fx"], 0.0, intr["cx"]], [0.0, intr["fy"], intr["cy"]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist = np.asarray(intr.get("coeffs", [0.0, 0.0, 0.0, 0.0, 0.0]), dtype=np.float64)
    depth_scale = float(cam_meta.get("depth_scale", 0.001))
    print(
        f"      OK: serial={cam_meta.get('serial_number')} rgb=:{cam_meta['zmq_port']} "
        f"depth=:{cam_meta.get('depth_zmq_port')} {intr['width']}x{intr['height']} "
        f"fx={intr['fx']:.2f} fy={intr['fy']:.2f}"
    )

    print(f"[2/3] 初始化只读 rt/lowstate 订阅 ({args.interface}) ...")
    from hpr_bp_g1.runtime.arm_sdk import lowstate_subscription

    reader = LowStateReader()
    board, detector = build_board(spec)
    stream = ChestStreamClient(args.camera_host, cam_meta)

    session_meta = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "camera_host": args.camera_host,
        "camera_key": args.camera_key,
        "camera_meta": cam_meta,
        "board_preset": args.board,
        "board_spec": spec,
        "wrist_frame": args.wrist_frame,
        "interface": args.interface,
    }
    (out_dir / "session.json").write_text(json.dumps(session_meta, indent=2, ensure_ascii=False) + "\n")

    app = CollectorApp(
        stream=stream,
        reader=reader,
        board=board,
        detector=detector,
        K=K,
        dist=dist,
        depth_scale=depth_scale,
        spec=spec,
        out_dir=out_dir,
        max_reproj_px=args.max_reproj_px,
        max_arm_speed=args.max_arm_speed,
        max_gap_ms=args.max_gap_ms,
    )

    web_server = None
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

            app.start_preview_loop()
            web_server = start_web_preview(app, args.web_port)

            print(f"[3/3] 采集会话目录：{out_dir}")
            print(
                f"      标定板：{args.board} ({spec['squares_x']}x{spec['squares_y']}, "
                f"sq={spec['square_length_m']*1000:.1f}mm, mk={spec['marker_length_m']*1000:.1f}mm)"
            )
            if web_server is not None:
                ip = local_ip_hint()
                print(f"\n>>> 实时画面浏览器预览（同局域网任意电脑/手机可打开）：")
                print(f"    http://{ip}:{args.web_port}\n")

            use_window = (not args.no_window) and bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
            if use_window:
                print(">>> 已同时打开桌面实时预览窗口（窗口内按 空格/回车 采集，U 撤销，Q/Esc 结束）。\n")
                run_tk_window(app)
            else:
                if not args.no_window:
                    print(">>> 当前会话无 DISPLAY，未弹出桌面窗口；请直接用上方浏览器地址查看实时画面（或加 DISPLAY=:0 在 Thor 桌面弹窗）。\n")
                run_terminal_loop(app)
    finally:
        app.stop_event.set()
        if app._preview_thread.is_alive():
            app._preview_thread.join(timeout=1.5)
        if web_server is not None:
            web_server.shutdown()
            web_server.server_close()
        stream.close()

    with app._lock:
        n_saved = len(app.saved_samples)
    print(f"\n采集完成，共保存 {n_saved} 组有效样本，目录：{out_dir}")
    if n_saved >= 8:
        print("下一步运行求解：")
        print(f"  ~/src/agent-harness/.pixi/envs/backpack/bin/python solve_chest_calib.py {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
