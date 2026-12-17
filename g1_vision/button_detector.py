"""Algorithmic RGB-D button detector in the camera optical coordinate frame."""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from .camera_client import CameraIntrinsics, RgbdFrame
from .kinematics import AnchorTransformResult, TransformResult


@dataclass(frozen=True)
class ButtonDetectorConfig:
    min_saturation: int = 90
    min_value: int = 30
    hue_range: tuple[int, int] | None = None  # OpenCV HSV hue [0, 179]; None accepts any vivid hue
    morph_kernel_px: int = 5
    erode_kernel_px: int = 7
    min_area_px: float = 150.0
    max_area_px: float = 50000.0
    min_circularity: float = 0.55
    min_fill_ratio: float = 0.55
    min_aspect_ratio: float = 0.55
    depth_min_m: float = 0.10
    depth_max_m: float = 3.00
    fit_local_plane: bool = True


@dataclass(frozen=True)
class ButtonDetection:
    u: float
    v: float
    radius_px: float
    bbox: tuple[int, int, int, int]
    area_px: float
    circularity: float
    fill_ratio: float
    aspect_ratio: float
    mean_hsv: tuple[float, float, float]
    score: float
    z_median_m: float
    z_std_m: float
    z_iqr_m: float
    depth_pixel_count: int
    est_diameter_mm: float
    camera_optical_xyz: tuple[float, float, float]
    contour: np.ndarray
    board_z_m: float | None = None
    protrusion_mm: float | None = None
    plane_residual_mm: float | None = None
    board_normal_opt: tuple[float, float, float] | None = None


def _build_color_mask(hsv: np.ndarray, cfg: ButtonDetectorConfig) -> np.ndarray:
    h_ch, s_ch, v_ch = cv2.split(hsv)
    cond = (s_ch >= cfg.min_saturation) & (v_ch >= cfg.min_value)
    if cfg.hue_range is not None:
        h_min, h_max = cfg.hue_range
        if h_min <= h_max:
            cond &= (h_ch >= h_min) & (h_ch <= h_max)
        else:
            # Wrap-around hue range (e.g. red: 170..10)
            cond &= (h_ch >= h_min) | (h_ch <= h_max)
    mask = cond.astype(np.uint8) * 255
    k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (cfg.morph_kernel_px, cfg.morph_kernel_px)
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return mask


def _fit_surrounding_plane(
    contour_mask: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: CameraIntrinsics,
    u: float,
    v: float,
    cfg: ButtonDetectorConfig,
) -> tuple[float, float, tuple[float, float, float]] | None:
    ring_outer = cv2.dilate(
        contour_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))
    )
    ring_inner = cv2.dilate(
        contour_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    )
    ring = (
        (ring_outer > 0)
        & (ring_inner == 0)
        & (depth_m > cfg.depth_min_m)
        & (depth_m < cfg.depth_max_m)
    )
    ys, xs = np.where(ring)
    if ys.size < 60:
        return None
    zs = depth_m[ys, xs].astype(np.float64)
    pts = np.stack(
        [
            (xs - intrinsics.cx) * zs / intrinsics.fx,
            (ys - intrinsics.cy) * zs / intrinsics.fy,
            zs,
        ],
        axis=1,
    )
    centroid = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - centroid, full_matrices=False)
    normal = vt[-1]
    if normal[2] > 0:
        normal = -normal
    ray = np.array(
        [(u - intrinsics.cx) / intrinsics.fx, (v - intrinsics.cy) / intrinsics.fy, 1.0],
        dtype=np.float64,
    )
    denom = float(ray @ normal)
    if abs(denom) < 1e-6:
        return None
    z_board = float((centroid @ normal) / denom)
    residual_mm = float(np.median(np.abs((pts - centroid) @ normal)) * 1000.0)
    return z_board, residual_mm, (float(normal[0]), float(normal[1]), float(normal[2]))


def detect_button(
    bgr: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: CameraIntrinsics,
    config: ButtonDetectorConfig | None = None,
) -> ButtonDetection | None:
    """Detect the highest-scoring circular salient button and deproject its 3D optical position."""
    cfg = config or ButtonDetectorConfig()
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = _build_color_mask(hsv, cfg)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    erode_k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (cfg.erode_kernel_px, cfg.erode_kernel_px)
    )

    best: ButtonDetection | None = None
    best_mask: np.ndarray | None = None

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < cfg.min_area_px or area > cfg.max_area_px:
            continue
        perim = float(cv2.arcLength(cnt, True))
        if perim <= 0.0:
            continue
        circularity = 4.0 * math.pi * area / (perim * perim)
        if circularity < cfg.min_circularity:
            continue
        (_, _), radius = cv2.minEnclosingCircle(cnt)
        fill_ratio = area / (math.pi * radius * radius + 1e-6)
        if fill_ratio < cfg.min_fill_ratio:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect = min(bw, bh) / max(bw, bh)
        if aspect < cfg.min_aspect_ratio:
            continue

        moments = cv2.moments(cnt)
        if moments["m00"] <= 0:
            continue
        u = float(moments["m10"] / moments["m00"])
        v = float(moments["m01"] / moments["m00"])

        c_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(c_mask, [cnt], -1, 255, -1)
        mean_hsv = tuple(float(c) for c in cv2.mean(hsv, mask=c_mask)[:3])

        eroded = cv2.erode(c_mask, erode_k)
        valid_depth = depth_m[
            (eroded > 0) & (depth_m > cfg.depth_min_m) & (depth_m < cfg.depth_max_m)
        ]
        if valid_depth.size == 0:
            valid_depth = depth_m[
                (c_mask > 0) & (depth_m > cfg.depth_min_m) & (depth_m < cfg.depth_max_m)
            ]
        if valid_depth.size == 0:
            continue

        z_med = float(np.median(valid_depth))
        z_std = float(np.std(valid_depth))
        z_iqr = float(np.percentile(valid_depth, 75) - np.percentile(valid_depth, 25))

        x_opt = (u - intrinsics.cx) * z_med / intrinsics.fx
        y_opt = (v - intrinsics.cy) * z_med / intrinsics.fy
        diam_mm = (2.0 * float(radius) / intrinsics.fx) * z_med * 1000.0
        score = circularity * fill_ratio * aspect * (mean_hsv[1] / 255.0)

        cand = ButtonDetection(
            u=u,
            v=v,
            radius_px=float(radius),
            bbox=(int(x), int(y), int(bw), int(bh)),
            area_px=area,
            circularity=circularity,
            fill_ratio=fill_ratio,
            aspect_ratio=aspect,
            mean_hsv=(mean_hsv[0], mean_hsv[1], mean_hsv[2]),
            score=score,
            z_median_m=z_med,
            z_std_m=z_std,
            z_iqr_m=z_iqr,
            depth_pixel_count=int(valid_depth.size),
            est_diameter_mm=diam_mm,
            camera_optical_xyz=(float(x_opt), float(y_opt), z_med),
            contour=cnt,
        )
        if best is None or cand.score > best.score:
            best = cand
            best_mask = c_mask

    if best is None:
        return None

    if cfg.fit_local_plane and best_mask is not None:
        plane = _fit_surrounding_plane(best_mask, depth_m, intrinsics, best.u, best.v, cfg)
        if plane is not None:
            z_board, residual_mm, normal_opt = plane
            best = ButtonDetection(
                u=best.u,
                v=best.v,
                radius_px=best.radius_px,
                bbox=best.bbox,
                area_px=best.area_px,
                circularity=best.circularity,
                fill_ratio=best.fill_ratio,
                aspect_ratio=best.aspect_ratio,
                mean_hsv=best.mean_hsv,
                score=best.score,
                z_median_m=best.z_median_m,
                z_std_m=best.z_std_m,
                z_iqr_m=best.z_iqr_m,
                depth_pixel_count=best.depth_pixel_count,
                est_diameter_mm=best.est_diameter_mm,
                camera_optical_xyz=best.camera_optical_xyz,
                contour=best.contour,
                board_z_m=z_board,
                protrusion_mm=(z_board - best.z_median_m) * 1000.0,
                plane_residual_mm=residual_mm,
                board_normal_opt=normal_opt,
            )

    return best


@dataclass(frozen=True)
class MultiFrameDetection:
    detection: ButtonDetection
    representative_frame: RgbdFrame
    valid_frames: int
    total_frames: int
    spread_mm: float
    per_frame_optical_xyz: tuple[tuple[float, float, float], ...]


def detect_button_multiframe(
    frames: list[RgbdFrame],
    config: ButtonDetectorConfig | None = None,
    *,
    min_valid: int = 3,
    max_spread_m: float = 0.015,
) -> tuple[MultiFrameDetection | None, str | None]:
    """Run detect_button across multiple frames, enforce 3D consistency, and return median 3D target."""
    if not frames:
        return None, "未采集到任何相机帧"
    cfg = config or ButtonDetectorConfig()
    valid_pairs: list[tuple[RgbdFrame, ButtonDetection]] = []
    for frame in frames:
        det = detect_button(frame.bgr, frame.depth_m, frame.metadata.intrinsics, cfg)
        if det is not None:
            valid_pairs.append((frame, det))

    needed = min(max(1, min_valid), len(frames))
    if len(valid_pairs) < needed:
        return (
            None,
            f"有效检出帧数不足（{len(valid_pairs)}/{len(frames)}，至少需要 {needed} 帧），"
            "请确认按键处于摄像头视野内且颜色/光照清晰",
        )

    pts = np.asarray([det.camera_optical_xyz for _, det in valid_pairs], dtype=np.float64)
    med_xyz = np.median(pts, axis=0)
    dists = np.linalg.norm(pts - med_xyz, axis=1)
    max_spread = float(dists.max())
    if max_spread > max_spread_m:
        return (
            None,
            f"多帧 3D 定位抖动过大（最大偏差 {max_spread*1000:.1f} mm > 阈值 {max_spread_m*1000:.1f} mm），"
            "请确认机器人站稳且按键周围无遮挡或干扰物",
        )

    rep_idx = int(np.argmin(dists))
    rep_frame, rep_det = valid_pairs[rep_idx]

    u_med = float(np.median([det.u for _, det in valid_pairs]))
    v_med = float(np.median([det.v for _, det in valid_pairs]))
    z_med = float(med_xyz[2])
    diam_med = float(np.median([det.est_diameter_mm for _, det in valid_pairs]))

    normals = [det.board_normal_opt for _, det in valid_pairs if det.board_normal_opt is not None]
    normal_med: tuple[float, float, float] | None = None
    if normals:
        n_arr = np.median(np.asarray(normals, dtype=np.float64), axis=0)
        n_norm = float(np.linalg.norm(n_arr))
        if n_norm > 1e-6:
            n_arr /= n_norm
            normal_med = (float(n_arr[0]), float(n_arr[1]), float(n_arr[2]))

    protrusions = [det.protrusion_mm for _, det in valid_pairs if det.protrusion_mm is not None]
    protrusion_med = float(np.median(protrusions)) if protrusions else None

    fused = ButtonDetection(
        u=u_med,
        v=v_med,
        radius_px=rep_det.radius_px,
        bbox=rep_det.bbox,
        area_px=rep_det.area_px,
        circularity=rep_det.circularity,
        fill_ratio=rep_det.fill_ratio,
        aspect_ratio=rep_det.aspect_ratio,
        mean_hsv=rep_det.mean_hsv,
        score=rep_det.score,
        z_median_m=z_med,
        z_std_m=rep_det.z_std_m,
        z_iqr_m=rep_det.z_iqr_m,
        depth_pixel_count=rep_det.depth_pixel_count,
        est_diameter_mm=diam_med,
        camera_optical_xyz=(float(med_xyz[0]), float(med_xyz[1]), float(med_xyz[2])),
        contour=rep_det.contour,
        board_z_m=rep_det.board_z_m,
        protrusion_mm=protrusion_med,
        plane_residual_mm=rep_det.plane_residual_mm,
        board_normal_opt=normal_med,
    )
    return (
        MultiFrameDetection(
            detection=fused,
            representative_frame=rep_frame,
            valid_frames=len(valid_pairs),
            total_frames=len(frames),
            spread_mm=max_spread * 1000.0,
            per_frame_optical_xyz=tuple(
                (float(p[0]), float(p[1]), float(p[2])) for p in pts
            ),
        ),
        None,
    )


def annotate_detection(
    bgr: np.ndarray,
    detection: ButtonDetection,
    transform: TransformResult | AnchorTransformResult | None = None,
) -> np.ndarray:
    """Render detection contour, crosshair, zoom inset, and 3D coordinates onto a BGR copy."""
    vis = bgr.copy()
    h, w = vis.shape[:2]
    cv2.drawContours(vis, [detection.contour], -1, (0, 255, 128), 2, cv2.LINE_AA)
    bx, by, bw, bh = detection.bbox
    cv2.rectangle(vis, (bx - 4, by - 4), (bx + bw + 4, by + bh + 4), (0, 230, 255), 1, cv2.LINE_AA)

    ui, vi = int(round(detection.u)), int(round(detection.v))
    cv2.line(vis, (ui - 14, vi), (ui + 14, vi), (0, 60, 255), 2, cv2.LINE_AA)
    cv2.line(vis, (ui, vi - 14), (ui, vi + 14), (0, 60, 255), 2, cv2.LINE_AA)
    cv2.circle(vis, (ui, vi), 3, (255, 255, 255), -1, cv2.LINE_AA)

    # Zoom inset at top-right (avoid overlapping detection)
    pad = max(45, int(round(detection.radius_px * 2.4)))
    y0, y1 = max(0, vi - pad), min(h, vi + pad)
    x0, x1 = max(0, ui - pad), min(w, ui + pad)
    if y1 > y0 and x1 > x0:
        zoom = cv2.resize(vis[y0:y1, x0:x1], (150, 150), interpolation=cv2.INTER_LINEAR)
        inset_x0 = 12 if ui > w * 0.65 else w - 162
        vis[12:162, inset_x0 : inset_x0 + 150] = zoom
        cv2.rectangle(vis, (inset_x0, 12), (inset_x0 + 150, 162), (0, 230, 255), 2)
        cv2.putText(
            vis, "Zoom", (inset_x0 + 6, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 230, 255), 1, cv2.LINE_AA
        )

    # Bottom coordinate banner
    overlay = vis.copy()
    cv2.rectangle(overlay, (10, h - 86), (485, h - 10), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.78, vis, 0.22, 0, vis)

    cx_m, cy_m, cz_m = detection.camera_optical_xyz
    cv2.putText(
        vis,
        f"Button px=({detection.u:.1f}, {detection.v:.1f})  diam={detection.est_diameter_mm:.1f}mm  Z={detection.z_median_m:.3f}m",
        (20, h - 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (240, 248, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        f"Cam(opt): X={cx_m:+.4f}, Y={cy_m:+.4f}, Z={cz_m:+.4f} m",
        (20, h - 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (125, 211, 252),
        1,
        cv2.LINE_AA,
    )
    if isinstance(transform, AnchorTransformResult):
        px_m, py_m, pz_m = transform.anchor_horiz_xyz
        label = f"Anchor  : X={px_m:+.4f}, Y={py_m:+.4f}, Z={pz_m:+.4f} m"
    elif isinstance(transform, TransformResult):
        px_m, py_m, pz_m = transform.pelvis_xyz
        label = f"Pelvis  : X={px_m:+.4f}, Y={py_m:+.4f}, Z={pz_m:+.4f} m"
    else:
        label = "Optical-only capture (awaiting anchor transform)"
    cv2.putText(
        vis,
        label,
        (20, h - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (134, 239, 172),
        1,
        cv2.LINE_AA,
    )
    return vis
