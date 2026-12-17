"""DDS-free multi-frame RGB-D capture & optical-frame button detection CLI.

Designed to be called safely from a CPU-isolated worker subprocess without touching
Unitree DDS / rt/lowstate. Outputs a single JSON object to stdout.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Sequence

import cv2
import numpy as np

from .button_detector import (
    ButtonDetectorConfig,
    annotate_detection,
    detect_button_multiframe,
)
from .camera_client import DEFAULT_CAMERA_HOST, DEFAULT_METADATA_PORT, G1HeadCameraClient


def capture_and_detect_optical(
    *,
    camera_host: str = DEFAULT_CAMERA_HOST,
    meta_port: int = DEFAULT_METADATA_PORT,
    timeout_ms: int = 4000,
    num_frames: int = 5,
    frame_interval_s: float = 0.04,
    min_valid: int = 3,
    max_spread_m: float = 0.015,
    detector_cfg: ButtonDetectorConfig | None = None,
    save_dir: Path | None = None,
    tag: str | None = None,
) -> dict[str, Any]:
    """Capture multiple RGB-D frames and return median optical-frame button detection."""
    t0 = time.time()
    cfg = detector_cfg or ButtonDetectorConfig()
    frames = []
    with G1HeadCameraClient(
        host=camera_host, metadata_port=meta_port, timeout_ms=timeout_ms
    ) as cam:
        meta = cam.metadata
        for i in range(max(1, num_frames)):
            frames.append(cam.capture())
            if i + 1 < num_frames and frame_interval_s > 0:
                time.sleep(frame_interval_s)

    multi, err = detect_button_multiframe(
        frames, cfg, min_valid=min_valid, max_spread_m=max_spread_m
    )
    elapsed_ms = (time.time() - t0) * 1000.0
    if multi is None:
        saved_rgb = None
        if save_dir is not None and frames:
            save_dir.mkdir(parents=True, exist_ok=True)
            prefix = tag or f"fail_{int(time.time())}"
            rgb_path = save_dir / f"{prefix}_rgb.jpg"
            cv2.imwrite(str(rgb_path), frames[-1].bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            saved_rgb = str(rgb_path)
        return {
            "ok": False,
            "error": err or "未检测到有效按键",
            "elapsed_ms": round(elapsed_ms, 1),
            "camera": {
                "host": meta.host,
                "serial_number": meta.serial_number,
                "status": meta.status,
            },
            "saved_rgb": saved_rgb,
        }

    det = multi.detection
    rep = multi.representative_frame
    saved: dict[str, str] = {}
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        prefix = tag or f"det_{int(time.time())}"
        rgb_path = save_dir / f"{prefix}_rgb.jpg"
        ann_path = save_dir / f"{prefix}_optical.jpg"
        depth_path = save_dir / f"{prefix}_depth.npy"
        cv2.imwrite(str(rgb_path), rep.bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        vis = annotate_detection(rep.bgr, det, None)
        cv2.imwrite(str(ann_path), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        np.save(str(depth_path), rep.depth_m)
        saved = {
            "rgb_path": str(rgb_path),
            "optical_annotated_path": str(ann_path),
            "depth_path": str(depth_path),
        }

    return {
        "ok": True,
        "timestamp": round(rep.rgb_ts, 3),
        "elapsed_ms": round(elapsed_ms, 1),
        "camera": {
            "host": meta.host,
            "serial_number": meta.serial_number,
            "image_shape": list(meta.image_shape),
            "depth_aligned_to": meta.depth_aligned_to,
            "status": meta.status,
        },
        "camera_optical_xyz": [round(x, 5) for x in det.camera_optical_xyz],
        "board_normal_opt": [round(x, 5) for x in det.board_normal_opt]
        if det.board_normal_opt is not None
        else None,
        "pixel": {
            "u": round(det.u, 2),
            "v": round(det.v, 2),
            "radius_px": round(det.radius_px, 2),
            "bbox": list(det.bbox),
        },
        "shape": {
            "area_px": round(det.area_px, 1),
            "circularity": round(det.circularity, 3),
            "fill_ratio": round(det.fill_ratio, 3),
            "est_diameter_mm": round(det.est_diameter_mm, 1),
            "protrusion_mm": round(det.protrusion_mm, 1) if det.protrusion_mm is not None else None,
        },
        "depth": {
            "z_median_m": round(det.z_median_m, 4),
            "z_std_mm": round(det.z_std_m * 1000.0, 2),
            "n_pixels": det.depth_pixel_count,
            "plane_residual_mm": round(det.plane_residual_mm, 2)
            if det.plane_residual_mm is not None
            else None,
        },
        "multiframe": {
            "valid_frames": multi.valid_frames,
            "total_frames": multi.total_frames,
            "spread_mm": round(multi.spread_mm, 2),
        },
        "saved": saved,
    }


def probe_camera(
    *,
    camera_host: str = DEFAULT_CAMERA_HOST,
    meta_port: int = DEFAULT_METADATA_PORT,
    timeout_ms: int = 3000,
) -> dict[str, Any]:
    client = G1HeadCameraClient(host=camera_host, metadata_port=meta_port, timeout_ms=timeout_ms)
    try:
        meta = client.fetch_metadata()
        return {
            "ok": True,
            "host": meta.host,
            "rgb_port": meta.rgb_port,
            "depth_port": meta.depth_port,
            "serial_number": meta.serial_number,
            "image_shape": list(meta.image_shape),
            "depth_aligned_to": meta.depth_aligned_to,
            "status": meta.status,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc), "host": camera_host, "meta_port": meta_port}
    finally:
        client.close()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DDS-free optical button detector for G1 head camera.")
    p.add_argument("--camera-host", default=DEFAULT_CAMERA_HOST)
    p.add_argument("--meta-port", type=int, default=DEFAULT_METADATA_PORT)
    p.add_argument("--timeout-ms", type=int, default=4000)
    p.add_argument("--probe-only", action="store_true", help="Only probe camera metadata readiness")
    p.add_argument("--frames", type=int, default=5)
    p.add_argument("--min-valid", type=int, default=3)
    p.add_argument("--max-spread-m", type=float, default=0.015)
    p.add_argument("--min-sat", type=int, default=90)
    p.add_argument("--min-val", type=int, default=30)
    p.add_argument("--hue", nargs=2, type=int, metavar=("H_MIN", "H_MAX"))
    p.add_argument("--depth-min", type=float, default=0.20)
    p.add_argument("--depth-max", type=float, default=1.20)
    p.add_argument("--save-dir", type=Path)
    p.add_argument("--tag", default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.probe_only:
        res = probe_camera(
            camera_host=args.camera_host,
            meta_port=args.meta_port,
            timeout_ms=args.timeout_ms,
        )
        print(json.dumps(res, ensure_ascii=False))
        return 0 if res["ok"] else 1

    cfg = ButtonDetectorConfig(
        min_saturation=args.min_sat,
        min_value=args.min_val,
        hue_range=(args.hue[0], args.hue[1]) if args.hue else None,
        depth_min_m=args.depth_min,
        depth_max_m=args.depth_max,
    )
    try:
        res = capture_and_detect_optical(
            camera_host=args.camera_host,
            meta_port=args.meta_port,
            timeout_ms=args.timeout_ms,
            num_frames=args.frames,
            min_valid=args.min_valid,
            max_spread_m=args.max_spread_m,
            detector_cfg=cfg,
            save_dir=args.save_dir,
            tag=args.tag,
        )
    except Exception as exc:
        res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(res, ensure_ascii=False))
    return 0 if res.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
