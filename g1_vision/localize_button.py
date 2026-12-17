"""CLI and Python entrypoint to localize a button in camera and pelvis frames on Unitree G1."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import cv2
import numpy as np

from .button_detector import ButtonDetection, ButtonDetectorConfig, annotate_detection, detect_button
from .camera_client import DEFAULT_CAMERA_HOST, DEFAULT_METADATA_PORT, G1HeadCameraClient, RgbdFrame
from .kinematics import (
    TransformResult,
    WaistState,
    read_live_waist_state,
    rotate_normal_to_pelvis,
    transform_camera_point,
)


@dataclass(frozen=True)
class LocalizationOutput:
    frame: RgbdFrame
    detection: ButtonDetection
    transform: TransformResult
    board_normal_pelvis: tuple[float, float, float] | None
    board_pelvis_tilt_deg: float | None
    board_world_tilt_deg: float | None

    def to_dict(self) -> dict[str, Any]:
        d = self.detection
        t = self.transform
        out: dict[str, Any] = {
            "timestamp": round(self.frame.rgb_ts, 3),
            "camera": {
                "host": self.frame.metadata.host,
                "serial_number": self.frame.metadata.serial_number,
                "image_shape": list(self.frame.metadata.image_shape),
                "depth_aligned_to": self.frame.metadata.depth_aligned_to,
            },
            "pixel": {
                "u": round(d.u, 2),
                "v": round(d.v, 2),
                "radius_px": round(d.radius_px, 2),
                "bbox": list(d.bbox),
            },
            "shape": {
                "area_px": round(d.area_px, 1),
                "circularity": round(d.circularity, 3),
                "fill_ratio": round(d.fill_ratio, 3),
                "est_diameter_mm": round(d.est_diameter_mm, 1),
                "protrusion_mm": round(d.protrusion_mm, 1) if d.protrusion_mm is not None else None,
            },
            "depth": {
                "z_median_m": round(d.z_median_m, 4),
                "z_std_mm": round(d.z_std_m * 1000.0, 2),
                "z_iqr_mm": round(d.z_iqr_m * 1000.0, 2),
                "n_pixels": d.depth_pixel_count,
                "local_board_z_m": round(d.board_z_m, 4) if d.board_z_m is not None else None,
                "plane_residual_mm": round(d.plane_residual_mm, 2)
                if d.plane_residual_mm is not None
                else None,
            },
            "waist": {
                "source": t.waist.source,
                "yaw_rad": round(t.waist.yaw_rad, 5),
                "roll_rad": round(t.waist.roll_rad, 5),
                "pitch_rad": round(t.waist.pitch_rad, 5),
                "deg": [round(x, 2) for x in t.waist.deg],
            },
            "coords_m": {
                "camera_optical_xyz": [round(x, 4) for x in t.camera_optical_xyz],
                "d435_link_xyz": [round(x, 4) for x in t.d435_link_xyz],
                "torso_link_xyz": [round(x, 4) for x in t.torso_link_xyz],
                "pelvis_xyz": [round(x, 4) for x in t.pelvis_xyz],
                "pelvis_zero_waist_xyz": [round(x, 4) for x in t.pelvis_zero_waist_xyz],
            },
        }
        if self.board_normal_pelvis is not None:
            out["board_normal_check"] = {
                "normal_optical": [round(x, 4) for x in d.board_normal_opt]
                if d.board_normal_opt is not None
                else None,
                "normal_pelvis": [round(x, 4) for x in self.board_normal_pelvis],
                "pelvis_tilt_deg": round(self.board_pelvis_tilt_deg, 2)
                if self.board_pelvis_tilt_deg is not None
                else None,
                "gravity_world_tilt_deg": round(self.board_world_tilt_deg, 2)
                if self.board_world_tilt_deg is not None
                else None,
            }
        return out


def _localize_frame(
    frame: RgbdFrame,
    waist: WaistState,
    detector_cfg: ButtonDetectorConfig,
    optical_offset_in_d435: Sequence[float] = (0.0, 0.0, 0.0),
) -> LocalizationOutput | None:
    detection = detect_button(frame.bgr, frame.depth_m, frame.metadata.intrinsics, detector_cfg)
    if detection is None:
        return None
    transform = transform_camera_point(
        detection.camera_optical_xyz, waist, optical_offset_in_d435=optical_offset_in_d435
    )
    normal_pelvis = None
    pelvis_tilt = None
    world_tilt = None
    if detection.board_normal_opt is not None:
        normal_pelvis, pelvis_tilt, world_tilt = rotate_normal_to_pelvis(
            detection.board_normal_opt, waist
        )
    return LocalizationOutput(
        frame=frame,
        detection=detection,
        transform=transform,
        board_normal_pelvis=normal_pelvis,
        board_pelvis_tilt_deg=pelvis_tilt,
        board_world_tilt_deg=world_tilt,
    )


def localize_once(
    camera_host: str = DEFAULT_CAMERA_HOST,
    metadata_port: int = DEFAULT_METADATA_PORT,
    interface: str = "enP2p1s0",
    waist_override: WaistState | None = None,
    detector_cfg: ButtonDetectorConfig | None = None,
    optical_offset_in_d435: Sequence[float] = (0.0, 0.0, 0.0),
) -> LocalizationOutput | None:
    """Capture one synchronized RGB-D frame, read live waist state (unless overridden), and localize."""
    cfg = detector_cfg or ButtonDetectorConfig()
    with G1HeadCameraClient(host=camera_host, metadata_port=metadata_port) as cam:
        frame = cam.capture()
    waist = waist_override if waist_override is not None else read_live_waist_state(interface)
    return _localize_frame(frame, waist, cfg, optical_offset_in_d435=optical_offset_in_d435)


def _save_outputs(out: LocalizationOutput, save_dir: Path) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_dir / "rgb_live.jpg"), out.frame.bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    np.save(str(save_dir / "depth_meters.npy"), out.frame.depth_m)
    vis = annotate_detection(out.frame.bgr, out.detection, out.transform)
    cv2.imwrite(str(save_dir / "button_annotated.jpg"), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    (save_dir / "result.json").write_text(
        json.dumps(out.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _print_human(out: LocalizationOutput) -> None:
    d = out.detection
    t = out.transform
    cx, cy, cz = t.camera_optical_xyz
    px, py, pz = t.pelvis_xyz
    yw, rl, pt = t.waist.deg
    print(
        f"[Button] px=({d.u:.1f}, {d.v:.1f}) diam={d.est_diameter_mm:.1f}mm "
        f"Z={d.z_median_m:.4f}m (std={d.z_std_m*1000:.1f}mm)"
    )
    print(f"  Camera optical (X-right, Y-down, Z-fwd): ({cx:+.4f}, {cy:+.4f}, {cz:+.4f}) m")
    print(f"  Pelvis         (X-fwd,   Y-left, Z-up) : ({px:+.4f}, {py:+.4f}, {pz:+.4f}) m")
    print(f"  Waist ({t.waist.source}): yaw={yw:+.2f} deg, roll={rl:+.2f} deg, pitch={pt:+.2f} deg")
    if out.board_world_tilt_deg is not None:
        print(f"  Sanity check: board tilt from vertical = {out.board_world_tilt_deg:+.2f} deg")
    print(f"  Motion CLI arg: --target {px:.4f} {py:.4f} {pz:.4f}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Localize a button from Unitree G1 head RealSense into camera and pelvis frames."
    )
    p.add_argument("--camera-host", default=DEFAULT_CAMERA_HOST, help="PC2 TeleImager host IP")
    p.add_argument("--meta-port", type=int, default=DEFAULT_METADATA_PORT, help="ZMQ metadata port")
    p.add_argument("--interface", default="enP2p1s0", help="Network interface for rt/lowstate DDS")
    p.add_argument(
        "--zero-waist",
        action="store_true",
        help="Assume zero waist angles (0, 0, 0) instead of reading rt/lowstate",
    )
    p.add_argument(
        "--waist",
        nargs=3,
        type=float,
        metavar=("YAW", "ROLL", "PITCH"),
        help="Manual waist angles in radians instead of reading rt/lowstate",
    )
    p.add_argument(
        "--optical-offset",
        nargs=3,
        type=float,
        default=(0.0, 0.0, 0.0),
        metavar=("DX", "DY", "DZ"),
        help="Optional calibrated RGB optical origin offset in d435_link frame (meters)",
    )
    p.add_argument("--min-sat", type=int, default=90, help="Minimum HSV saturation (0..255)")
    p.add_argument("--min-val", type=int, default=30, help="Minimum HSV value (0..255)")
    p.add_argument(
        "--hue",
        nargs=2,
        type=int,
        metavar=("H_MIN", "H_MAX"),
        help="Optional OpenCV HSV hue filter (0..179), e.g. --hue 95 135 for blue",
    )
    p.add_argument("--save-dir", type=Path, help="Save rgb, depth, annotated image and result.json")
    p.add_argument("--json", action="store_true", help="Output JSON only")
    p.add_argument("--target-only", action="store_true", help="Output '--target X Y Z' only")
    p.add_argument("--loop", action="store_true", help="Run continuously until Ctrl+C")
    p.add_argument("--hz", type=float, default=2.0, help="Loop rate when --loop is enabled")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    det_cfg = ButtonDetectorConfig(
        min_saturation=args.min_sat,
        min_value=args.min_val,
        hue_range=(args.hue[0], args.hue[1]) if args.hue else None,
    )

    waist_override: WaistState | None = None
    if args.waist is not None:
        waist_override = WaistState(
            yaw_rad=args.waist[0],
            roll_rad=args.waist[1],
            pitch_rad=args.waist[2],
            source="manual_cli",
        )
    elif args.zero_waist:
        waist_override = WaistState(0.0, 0.0, 0.0, source="zero_waist")

    with G1HeadCameraClient(host=args.camera_host, metadata_port=args.meta_port) as cam:
        period = 1.0 / max(args.hz, 0.1)
        try:
            while True:
                t0 = time.time()
                frame = cam.capture()
                waist = (
                    waist_override
                    if waist_override is not None
                    else read_live_waist_state(args.interface)
                )
                out = _localize_frame(
                    frame, waist, det_cfg, optical_offset_in_d435=args.optical_offset
                )
                if out is None:
                    if args.json:
                        print(json.dumps({"detected": False}, ensure_ascii=False))
                    else:
                        print("No button detected in current frame.", file=sys.stderr)
                    if not args.loop:
                        return 2
                else:
                    if args.save_dir is not None:
                        _save_outputs(out, args.save_dir)
                    if args.target_only:
                        px, py, pz = out.transform.pelvis_xyz
                        print(f"--target {px:.4f} {py:.4f} {pz:.4f}")
                    elif args.json:
                        print(json.dumps(out.to_dict(), indent=2, ensure_ascii=False))
                    else:
                        _print_human(out)
                    if not args.loop:
                        return 0

                sleep_s = period - (time.time() - t0)
                if sleep_s > 0:
                    time.sleep(sleep_s)
        except KeyboardInterrupt:
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
