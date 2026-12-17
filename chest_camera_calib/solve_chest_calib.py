#!/usr/bin/env python3
"""Solve Unitree G1 chest_camera eye-to-hand calibration (T_{torso_link <- chest_optical}).

Pipeline:
  1. Compute exact Pinocchio FK T_{torso_link <- right_wrist_yaw_link} for each sample.
  2. Initialize T_{torso_link <- chest_optical} via all 5 cv2.calibrateHandEye methods
     (Eye-to-Hand formulation: pass T_{wrist <- torso} = inv(T_{torso <- wrist}) as gripper2base).
  3. Globally refine both T_{torso_link <- chest_optical} and T_{wrist <- board} (12 DoF)
     by minimizing 2D pixel reprojection error over all detected ChArUco corners (soft-L1).
  4. Run Leave-One-Out Cross-Validation (LOOCV) + RGB-D depth consistency check.
  5. Export chest_extrinsics.json (compatible with agent-harness / PelvisTracker).

Run on Thor with:
  ~/src/agent-harness/.pixi/envs/backpack/bin/python solve_chest_calib.py <session_dir>
  ~/src/agent-harness/.pixi/envs/backpack/bin/python solve_chest_calib.py --self-test
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HARNESS_ROOT = Path.home() / "src" / "agent-harness"
for _mod in ("hpr-bp-g1", "hpr-bp-g1-bridge"):
    _p = str(HARNESS_ROOT / "modules" / _mod / "src")
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Standard optical frame (+X right, +Y down, +Z forward) inside link frame (+X fwd, +Y left, +Z up)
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
    rv = Rotation.from_matrix(T[:3, :3]).as_rotvec()
    return np.concatenate([rv, T[:3, 3]])


def unpack_se3(vec6: np.ndarray) -> np.ndarray:
    R = Rotation.from_rotvec(vec6[:3]).as_matrix()
    return make_T(R, vec6[3:6])


def average_se3(transforms: list[np.ndarray]) -> np.ndarray:
    """Chordal / Frobenius mean of SE(3) transforms."""
    R_sum = sum(T[:3, :3] for T in transforms)
    U, _, Vt = np.linalg.svd(R_sum)
    R_mean = U @ Vt
    if np.linalg.det(R_mean) < 0:
        U[:, -1] *= -1
        R_mean = U @ Vt
    t_mean = np.mean([T[:3, 3] for T in transforms], axis=0)
    return make_T(R_mean, t_mean)


def rot_to_rpy_xyz(R: np.ndarray) -> tuple[float, float, float]:
    """URDF fixed-axis XYZ (roll, pitch, yaw) Euler angles matching Pinocchio rpyToMatrix."""
    # R = Rz(yaw) @ Ry(pitch) @ Rx(roll) -> intrinsic ZYX = extrinsic XYZ
    rpy = Rotation.from_matrix(R).as_euler("xyz", degrees=False)
    return (float(rpy[0]), float(rpy[1]), float(rpy[2]))


def project_points_pinhole(pts_cam: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    rvec = np.zeros((3, 1), dtype=np.float64)
    tvec = np.zeros((3, 1), dtype=np.float64)
    proj, _ = cv2.projectPoints(pts_cam.reshape(-1, 1, 3), rvec, tvec, K, dist)
    return proj.reshape(-1, 2)


def compute_residuals(
    params12: np.ndarray,
    T_torso_from_wrist_list: list[np.ndarray],
    obj_pts_list: list[np.ndarray],
    img_pts_list: list[np.ndarray],
    K: np.ndarray,
    dist: np.ndarray,
) -> np.ndarray:
    T_tc = unpack_se3(params12[:6])      # T_{torso <- chest_optical}
    T_wb = unpack_se3(params12[6:12])    # T_{wrist <- board}
    T_ct = inv_T(T_tc)                   # T_{chest_optical <- torso}

    residuals = []
    for T_tw, obj_pts, img_pts in zip(T_torso_from_wrist_list, obj_pts_list, img_pts_list):
        # T_{chest_optical <- board} = T_{chest_optical <- torso} @ T_{torso <- wrist} @ T_{wrist <- board}
        T_cb = T_ct @ T_tw @ T_wb
        pts_cam = (T_cb[:3, :3] @ obj_pts.T).T + T_cb[:3, 3]
        proj = project_points_pinhole(pts_cam, K, dist)
        residuals.append((proj - img_pts).ravel())
    return np.concatenate(residuals)


def solve_hand_eye_core(
    T_torso_from_wrist_list: list[np.ndarray],
    T_cam_from_board_list: list[np.ndarray],
    obj_pts_list: list[np.ndarray],
    img_pts_list: list[np.ndarray],
    K: np.ndarray,
    dist: np.ndarray,
    *,
    robust_loss: str = "soft_l1",
    f_scale: float = 1.5,
) -> dict[str, Any]:
    """Initialize with cv2.calibrateHandEye (all 5 methods), then globally refine 2D reprojection."""
    # Eye-to-Hand identity:
    #   inv(T_{torso <- wrist}) @ T_{torso <- cam} @ T_{cam <- board} = T_{wrist <- board} (constant)
    R_w2t_list = []
    t_w2t_list = []
    R_b2c_list = []
    t_b2c_list = []
    for T_tw, T_cb in zip(T_torso_from_wrist_list, T_cam_from_board_list):
        T_wt = inv_T(T_tw)
        R_w2t_list.append(T_wt[:3, :3])
        t_w2t_list.append(T_wt[:3, 3].reshape(3, 1))
        R_b2c_list.append(T_cb[:3, :3])
        t_b2c_list.append(T_cb[:3, 3].reshape(3, 1))

    methods = [
        ("TSAI", cv2.CALIB_HAND_EYE_TSAI),
        ("PARK", cv2.CALIB_HAND_EYE_PARK),
        ("HORAUD", cv2.CALIB_HAND_EYE_HORAUD),
        ("ANDREFF", cv2.CALIB_HAND_EYE_ANDREFF),
        ("DANIILIDIS", cv2.CALIB_HAND_EYE_DANIILIDIS),
    ]

    init_candidates: list[dict[str, Any]] = []
    for name, flag in methods:
        try:
            R_tc, t_tc = cv2.calibrateHandEye(R_w2t_list, t_w2t_list, R_b2c_list, t_b2c_list, method=flag)
            if not (np.isfinite(R_tc).all() and np.isfinite(t_tc).all()):
                continue
            T_tc = make_T(R_tc, t_tc)
            # Implied T_{wrist <- board} for each view: inv(T_{torso <- wrist}) @ T_{torso <- cam} @ T_{cam <- board}
            T_wb_views = [inv_T(T_tw) @ T_tc @ T_cb for T_tw, T_cb in zip(T_torso_from_wrist_list, T_cam_from_board_list)]
            T_wb = average_se3(T_wb_views)
            p0 = np.concatenate([pack_se3(T_tc), pack_se3(T_wb)])
            res0 = compute_residuals(p0, T_torso_from_wrist_list, obj_pts_list, img_pts_list, K, dist)
            rms0 = float(np.sqrt(np.mean(res0.reshape(-1, 2) ** 2) * 2.0))
            init_candidates.append({"method": name, "rms_px": rms0, "T_tc": T_tc, "T_wb": T_wb, "p0": p0})
        except Exception:
            continue

    if not init_candidates:
        raise RuntimeError("所有 cv2.calibrateHandEye 初始化方法均失败，请检查样本姿态多样性与角点质量。")

    init_candidates.sort(key=lambda item: item["rms_px"])
    best_init = init_candidates[0]

    opt = least_squares(
        compute_residuals,
        best_init["p0"],
        args=(T_torso_from_wrist_list, obj_pts_list, img_pts_list, K, dist),
        loss=robust_loss,
        f_scale=f_scale,
        max_nfev=2000,
    )
    T_tc_opt = unpack_se3(opt.x[:6])
    T_wb_opt = unpack_se3(opt.x[6:12])
    T_ct_opt = inv_T(T_tc_opt)

    per_sample_rms: list[float] = []
    per_sample_3d_err_m: list[float] = []
    all_err_px = []
    for T_tw, T_cb, obj_pts, img_pts in zip(
        T_torso_from_wrist_list, T_cam_from_board_list, obj_pts_list, img_pts_list
    ):
        T_cb_pred = T_ct_opt @ T_tw @ T_wb_opt
        pts_cam = (T_cb_pred[:3, :3] @ obj_pts.T).T + T_cb_pred[:3, 3]
        proj = project_points_pinhole(pts_cam, K, dist)
        errs = np.linalg.norm(proj - img_pts, axis=1)
        all_err_px.append(errs)
        per_sample_rms.append(float(np.sqrt(np.mean(errs ** 2))))

        # 3D center consistency in torso frame: FK predicted vs camera PnP projected via T_tc
        center_obj = obj_pts.mean(axis=0)
        p_torso_fk = (T_tw @ T_wb_opt @ np.append(center_obj, 1.0))[:3]
        p_torso_cam = (T_tc_opt @ T_cb @ np.append(center_obj, 1.0))[:3]
        per_sample_3d_err_m.append(float(np.linalg.norm(p_torso_fk - p_torso_cam)))

    all_err_px_arr = np.concatenate(all_err_px)
    return {
        "T_torso_from_optical": T_tc_opt,
        "T_wrist_from_board": T_wb_opt,
        "init_summary": [{"method": c["method"], "init_rms_px": round(c["rms_px"], 3)} for c in init_candidates],
        "best_init_method": best_init["method"],
        "reproj_rms_px": float(np.sqrt(np.mean(all_err_px_arr ** 2))),
        "reproj_mean_px": float(np.mean(all_err_px_arr)),
        "reproj_max_px": float(np.max(all_err_px_arr)),
        "per_sample_rms_px": per_sample_rms,
        "per_sample_3d_err_mm": [e * 1000.0 for e in per_sample_3d_err_m],
        "mean_3d_err_mm": float(np.mean(per_sample_3d_err_m) * 1000.0),
        "max_3d_err_mm": float(np.max(per_sample_3d_err_m) * 1000.0),
    }


def compute_fk_torso_to_wrist(samples: list[dict[str, Any]], wrist_frame: str) -> tuple[list[np.ndarray], np.ndarray | None]:
    import pinocchio as pin
    from hpr_bp_g1.config import robot_model_paths
    from hpr_bp_g1.motion.joints import BODY_JOINTS, URDF_NAME

    urdf_path, _ = robot_model_paths("g1-bp")
    model = pin.buildModelFromUrdf(str(urdf_path))
    data = model.createData()
    torso_id = model.getFrameId("torso_link")
    wrist_id = model.getFrameId(wrist_frame)
    d455_id = model.getFrameId("d455_link") if model.existFrame("d455_link") else None

    joint_idx = {}
    for j in BODY_JOINTS:
        name = URDF_NAME[j]
        if model.existJointName(name):
            joint_idx[j] = model.joints[model.getJointId(name)].idx_q

    T_list = []
    q = pin.neutral(model)
    d455_in_torso = None
    for s in samples:
        q_raw = s["lowstate"]["q"]
        q[:] = pin.neutral(model)
        for j, idx_q in joint_idx.items():
            q[idx_q] = float(q_raw[j])
        pin.framesForwardKinematics(model, data, q)
        T_tw = data.oMf[torso_id].actInv(data.oMf[wrist_id]).homogeneous.copy()
        T_list.append(T_tw)
        if d455_id is not None and d455_in_torso is None:
            d455_in_torso = data.oMf[torso_id].actInv(data.oMf[d455_id]).homogeneous.copy()
    return T_list, d455_in_torso


def run_self_test() -> int:
    """Synthetic ground-truth verification of Eye-to-Hand formulation and bundle adjustment."""
    rng = np.random.default_rng(42)
    K = np.array([[604.14, 0.0, 324.60], [0.0, 603.15, 248.40], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros(5, dtype=np.float64)

    # True torso -> chest_link (pitched up 28 deg) -> chest_optical
    R_link_true = Rotation.from_euler("xyz", [0.02, math.radians(-28.0), -0.015]).as_matrix()
    t_link_true = np.array([0.095, 0.020, 0.285])
    T_tc_true = make_T(R_link_true @ R_LINK_FROM_OPTICAL, t_link_true)
    T_ct_true = inv_T(T_tc_true)

    # True wrist -> board
    R_wb_true = Rotation.from_euler("xyz", [0.4, -0.3, 1.2]).as_matrix()
    t_wb_true = np.array([0.06, -0.02, 0.015])
    T_wb_true = make_T(R_wb_true, t_wb_true)

    # 9 interior ChArUco corners (Page 2: 4x4, 18 mm)
    obj_pts = np.array(
        [[(c + 1) * 0.018, (r + 1) * 0.018, 0.0] for r in range(3) for c in range(3)],
        dtype=np.float64,
    )

    T_tw_list, T_cb_list, obj_list, img_list = [], [], [], []
    for _ in range(20):
        # Generate random board pose visible in front of chest camera
        R_cb = Rotation.from_euler("xyz", rng.uniform([-0.6, -0.6, -1.2], [0.6, 0.6, 1.2])).as_matrix()
        t_cb = rng.uniform([-0.12, -0.10, 0.30], [0.12, 0.10, 0.50])
        T_cb = make_T(R_cb, t_cb)
        # Consistent wrist pose: T_tw = T_tc @ T_cb @ inv(T_wb)
        T_tw = T_tc_true @ T_cb @ inv_T(T_wb_true)

        pts_cam = (R_cb @ obj_pts.T).T + t_cb
        img_pts = project_points_pinhole(pts_cam, K, dist) + rng.normal(0.0, 0.25, size=(len(obj_pts), 2))
        ok, rv, tv = cv2.solvePnP(obj_pts, img_pts, K, dist)
        assert ok
        R_pnp, _ = cv2.Rodrigues(rv)
        T_tw_list.append(T_tw)
        T_cb_list.append(make_T(R_pnp, tv))
        obj_list.append(obj_pts)
        img_list.append(img_pts)

    res = solve_hand_eye_core(T_tw_list, T_cb_list, obj_list, img_list, K, dist)
    T_tc_est = res["T_torso_from_optical"]
    T_wb_est = res["T_wrist_from_board"]
    pos_err_mm = float(np.linalg.norm(T_tc_est[:3, 3] - T_tc_true[:3, 3]) * 1000.0)
    rot_err_deg = float(np.degrees(Rotation.from_matrix(T_tc_est[:3, :3].T @ T_tc_true[:3, :3]).magnitude()))
    wb_err_mm = float(np.linalg.norm(T_wb_est[:3, 3] - T_wb_true[:3, 3]) * 1000.0)
    print(
        f"[SELF-TEST PASS] init={res['best_init_method']} reproj_rms={res['reproj_rms_px']:.3f} px | "
        f"cam_pos_err={pos_err_mm:.3f} mm, cam_rot_err={rot_err_deg:.3f} deg | "
        f"board_offset_err={wb_err_mm:.3f} mm"
    )
    assert pos_err_mm < 1.5 and rot_err_deg < 0.3 and wb_err_mm < 1.5
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_dir", nargs="?", type=Path, help="collect_chest_calib.py 生成的会话目录")
    parser.add_argument("--drop-above-px", type=float, default=3.5,
                        help="自动剔除重投影 RMS 大于该阈值的异常样本并重解（0 表示不剔除）")
    parser.add_argument("--self-test", action="store_true", help="运行合成真值自检，验证数学公式")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()
    if args.session_dir is None:
        parser.error("请提供采集会话目录，或使用 --self-test")

    session_dir = args.session_dir.resolve()
    session_meta = json.loads((session_dir / "session.json").read_text(encoding="utf-8"))
    spec = session_meta["board_spec"]
    cam_meta = session_meta["camera_meta"]
    wrist_frame = session_meta.get("wrist_frame", "right_wrist_yaw_link")
    intr = cam_meta["intrinsics"]
    K = np.array(
        [[intr["fx"], 0.0, intr["cx"]], [0.0, intr["fy"], intr["cy"]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist = np.asarray(intr.get("coeffs", [0.0, 0.0, 0.0, 0.0, 0.0]), dtype=np.float64)

    # Build board to obtain exact 3D corner coordinates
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
    all_chess_corners = np.asarray(board.getChessboardCorners(), dtype=np.float64)

    sample_paths = sorted(session_dir.glob("sample_*.json"))
    if len(sample_paths) < 6:
        raise SystemExit(f"有效样本过少 ({len(sample_paths)} 组)，至少需要 6 组（建议 18–25 组）。")

    samples = [json.loads(p.read_text(encoding="utf-8")) for p in sample_paths]
    T_tw_all, d455_in_torso = compute_fk_torso_to_wrist(samples, wrist_frame)

    T_cb_all, obj_all, img_all = [], [], []
    for s in samples:
        det = s["detection"]
        R_cb, _ = cv2.Rodrigues(np.asarray(det["rvec"], dtype=np.float64))
        T_cb_all.append(make_T(R_cb, np.asarray(det["tvec"], dtype=np.float64)))
        ids = np.asarray(det["charuco_ids"], dtype=int)
        obj_all.append(all_chess_corners[ids])
        img_all.append(np.asarray(det["charuco_corners_px"], dtype=np.float64))

    active_idx = list(range(len(samples)))
    res = solve_hand_eye_core(T_tw_all, T_cb_all, obj_all, img_all, K, dist)

    dropped = []
    if args.drop_above_px > 0 and len(active_idx) > 10:
        kept = [i for i, e in enumerate(res["per_sample_rms_px"]) if e <= args.drop_above_px]
        if 8 <= len(kept) < len(active_idx):
            dropped = [samples[i]["stem"] for i in active_idx if i not in kept]
            active_idx = kept
            res = solve_hand_eye_core(
                [T_tw_all[i] for i in active_idx],
                [T_cb_all[i] for i in active_idx],
                [obj_all[i] for i in active_idx],
                [img_all[i] for i in active_idx],
                K,
                dist,
            )

    # Leave-One-Out Cross-Validation (LOOCV)
    loocv_3d_mm: list[float] = []
    loocv_px: list[float] = []
    if len(active_idx) >= 8:
        sub_tw = [T_tw_all[i] for i in active_idx]
        sub_cb = [T_cb_all[i] for i in active_idx]
        sub_obj = [obj_all[i] for i in active_idx]
        sub_img = [img_all[i] for i in active_idx]
        p_full = np.concatenate([pack_se3(res["T_torso_from_optical"]), pack_se3(res["T_wrist_from_board"])])
        for leave in range(len(active_idx)):
            tr = [k for k in range(len(active_idx)) if k != leave]
            opt_l = least_squares(
                compute_residuals,
                p_full,
                args=([sub_tw[k] for k in tr], [sub_obj[k] for k in tr], [sub_img[k] for k in tr], K, dist),
                loss="soft_l1",
                f_scale=1.5,
                max_nfev=400,
            )
            T_tc_l = unpack_se3(opt_l.x[:6])
            T_wb_l = unpack_se3(opt_l.x[6:12])
            T_cb_pred = inv_T(T_tc_l) @ sub_tw[leave] @ T_wb_l
            pts_cam = (T_cb_pred[:3, :3] @ sub_obj[leave].T).T + T_cb_pred[:3, 3]
            proj = project_points_pinhole(pts_cam, K, dist)
            loocv_px.append(float(np.sqrt(np.mean(np.sum((proj - sub_img[leave]) ** 2, axis=1)))))

            center_obj = sub_obj[leave].mean(axis=0)
            p_fk = (sub_tw[leave] @ T_wb_l @ np.append(center_obj, 1.0))[:3]
            p_cam = (T_tc_l @ sub_cb[leave] @ np.append(center_obj, 1.0))[:3]
            loocv_3d_mm.append(float(np.linalg.norm(p_fk - p_cam) * 1000.0))

    # Depth stream vs FK-predicted Z consistency check
    T_ct_opt = inv_T(res["T_torso_from_optical"])
    depth_diffs_mm = []
    for idx in active_idx:
        dc = samples[idx].get("depth_check")
        if dc and dc.get("center_depth_m") is not None:
            center_obj = obj_all[idx].mean(axis=0)
            p_cam_fk = (T_ct_opt @ T_tw_all[idx] @ res["T_wrist_from_board"] @ np.append(center_obj, 1.0))[:3]
            depth_diffs_mm.append(float((dc["center_depth_m"] - p_cam_fk[2]) * 1000.0))

    # Convert T_{torso <- chest_optical} into URDF link frame T_{torso <- chest_link}
    T_tc = res["T_torso_from_optical"]
    T_torso_from_link = make_T(T_tc[:3, :3] @ R_LINK_FROM_OPTICAL.T, T_tc[:3, 3])
    link_xyz = T_torso_from_link[:3, 3].tolist()
    link_rpy_rad = list(rot_to_rpy_xyz(T_torso_from_link[:3, :3]))
    link_rpy_deg = [math.degrees(v) for v in link_rpy_rad]

    output = {
        "calibrated_at": datetime.now(timezone.utc).isoformat(),
        "session_dir": str(session_dir),
        "camera_key": session_meta.get("camera_key", "chest_camera"),
        "camera_serial": cam_meta.get("serial_number"),
        "parent_frame": "torso_link",
        "wrist_frame": wrist_frame,
        "optical_rpy_rad": list(OPTICAL_RPY_RAD),
        "torso_to_chest_link": {
            "xyz_m": [round(v, 6) for v in link_xyz],
            "rpy_rad": [round(v, 6) for v in link_rpy_rad],
            "rpy_deg": [round(v, 3) for v in link_rpy_deg],
        },
        "T_torso_from_optical": T_tc.tolist(),
        "T_wrist_from_board": res["T_wrist_from_board"].tolist(),
        "intrinsics": intr,
        "samples_total": len(samples),
        "samples_used": len(active_idx),
        "samples_dropped": dropped,
        "metrics": {
            "best_init_method": res["best_init_method"],
            "init_candidates": res["init_summary"],
            "reproj_rms_px": round(res["reproj_rms_px"], 3),
            "reproj_mean_px": round(res["reproj_mean_px"], 3),
            "reproj_max_px": round(res["reproj_max_px"], 3),
            "train_3d_mean_mm": round(res["mean_3d_err_mm"], 2),
            "train_3d_max_mm": round(res["max_3d_err_mm"], 2),
            "loocv_reproj_rms_mean_px": round(float(np.mean(loocv_px)), 3) if loocv_px else None,
            "loocv_3d_mean_mm": round(float(np.mean(loocv_3d_mm)), 2) if loocv_3d_mm else None,
            "loocv_3d_max_mm": round(float(np.max(loocv_3d_mm)), 2) if loocv_3d_mm else None,
            "depth_minus_fk_z_mean_mm": round(float(np.mean(depth_diffs_mm)), 2) if depth_diffs_mm else None,
            "depth_minus_fk_z_std_mm": round(float(np.std(depth_diffs_mm)), 2) if depth_diffs_mm else None,
        },
        "per_sample": [
            {
                "stem": samples[idx]["stem"],
                "reproj_rms_px": round(res["per_sample_rms_px"][k], 3),
                "err_3d_mm": round(res["per_sample_3d_err_mm"][k], 2),
            }
            for k, idx in enumerate(active_idx)
        ],
    }

    out_path = session_dir / "chest_extrinsics.json"
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n================ 胸口相机手眼标定结果 ================")
    print(f"使用样本：{len(active_idx)}/{len(samples)}" + (f"（已剔除异常：{dropped}）" if dropped else ""))
    print(f"torso_link -> chest_link:")
    print(f"  xyz (m)   = [{link_xyz[0]:+.5f}, {link_xyz[1]:+.5f}, {link_xyz[2]:+.5f}]")
    print(f"  rpy (deg) = [{link_rpy_deg[0]:+.2f}, {link_rpy_deg[1]:+.2f}, {link_rpy_deg[2]:+.2f}]  (pitch 负值=向上仰)")
    if d455_in_torso is not None:
        d_xyz = d455_in_torso[:3, 3]
        d_rpy = [math.degrees(v) for v in rot_to_rpy_xyz(d455_in_torso[:3, :3])]
        print(f"对照 URDF d455_link:")
        print(f"  xyz (m)   = [{d_xyz[0]:+.5f}, {d_xyz[1]:+.5f}, {d_xyz[2]:+.5f}]")
        print(f"  rpy (deg) = [{d_rpy[0]:+.2f}, {d_rpy[1]:+.2f}, {d_rpy[2]:+.2f}]")
    m = output["metrics"]
    print(f"重投影误差：RMS = {m['reproj_rms_px']} px, Max = {m['reproj_max_px']} px")
    print(f"3D 位置一致：Mean = {m['train_3d_mean_mm']} mm, Max = {m['train_3d_max_mm']} mm")
    if m["loocv_3d_mean_mm"] is not None:
        print(f"留一法交叉验证 (LOOCV)：重投影 {m['loocv_reproj_rms_mean_px']} px | 3D Mean = {m['loocv_3d_mean_mm']} mm, Max = {m['loocv_3d_max_mm']} mm")
    if m["depth_minus_fk_z_mean_mm"] is not None:
        print(f"深度流一致性 (Depth - FK_Z)：均值 {m['depth_minus_fk_z_mean_mm']:+.2f} mm, 标准差 {m['depth_minus_fk_z_std_mm']:.2f} mm")
    print(f"已保存：{out_path}")
    print("======================================================\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
